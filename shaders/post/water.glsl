#ifndef ENGINE_WATER_GLSL
#define ENGINE_WATER_GLSL

#include "post/water_field.glsl"

// Vertical atlases: level L is rows [L, L+1) * fieldSize.
layout(set = 0, binding = 25) uniform sampler2D waterHeights;
layout(set = 0, binding = 27) uniform sampler2D waterBreakers;

// Past the outermost level its waves go on mirrored, at the local still level. The analytic surface would be exact,
// but costs far more than anybody can see four kilometres away, and copied into every lookup it made drivers take
// minutes over this shader.
float distantWaterHeight(vec2 xz) {
    const int level = fieldLevels - 1;
    const float inner = float(fieldSize) - 4.0;
    vec2 q = (xz - fieldOrigin(level)) / fieldTexel(level) - 2.0;
    q = 2.0 + inner - abs(mod(q, 2.0 * inner) - inner);
    vec2 texel = vec2(q.x, q.y + float(level * fieldSize));
    return stillLevel(xz) - stillLevel(fieldOrigin(level) + q * fieldTexel(level))
        + textureLod(waterHeights, texel / vec2(fieldSize, fieldSize * fieldLevels), 0.0).r;
}

// Height (and, in the inner levels, breaker data) from the finest cached
// level that holds the point. Near a level's edge it blends into the next
// one. Only regional water has the cache (post/water_field.comp).
float waterHeight(vec2 xz) {
    if (!regionalWater()) return waterHeightAnalytic(xz);
    float height = 0.0, remaining = 1.0;
    vec4 breaker = vec4(0.0);
    float breakerWeight = 0.0;
    // Only the water within 90 m of the camera reads breaker data.
    bool nearCamera = distance(frame.cameraPosition.xz, xz) < 92.0;
    for (int level = 0; level < fieldLevels && remaining > 0.0; ++level) {
        vec2 q = (xz - fieldOrigin(level)) / fieldTexel(level);
        float edge = min(min(q.x, q.y), min(float(fieldSize) - q.x, float(fieldSize) - q.y));
        if (edge < 2.0) continue;
        // Full weight from 32 texels inside the edge; the rest goes outward.
        float w = remaining * clamp((edge - 2.0) / 30.0, 0.0, 1.0);
        vec2 texel = vec2(q.x, q.y + float(level * fieldSize));
        height += w * textureLod(waterHeights, texel / vec2(fieldSize, fieldSize * fieldLevels), 0.0).r;
        if (nearCamera && level < fieldBreakerLevels) {
            breaker += w * textureLod(waterBreakers, texel / vec2(fieldSize, fieldSize * fieldBreakerLevels), 0.0);
            breakerWeight += w;
        }
        remaining -= w;
    }
    if (remaining > 0.0) height += remaining * distantWaterHeight(xz);
    if (breakerWeight > 0.0) {
        breaker /= breakerWeight;
        // x: phase in cycles, y: wavelength, z: curl, w: relief.
        Breaker b = Breaker(0.,0.,0.,0.,0.,0.,0.,1.);
        b.wavelength = max(breaker.y, 1e-3);
        b.d = -swellPhase(breaker.x, frame.waterOptics.z) * b.wavelength;
        b.curl = breaker.z;
        b.relief = breaker.w;
        lastBreaker = b;
        lastBreakerAt = xz;
    }
    return height;
}
vec2 waterCellSize() {
    return (frame.waterMaximum.xz - frame.waterMinimum.xz) / vec2(waterGrid - 1);
}

vec3 waterNormal(vec2 xz, float footprint) {
    vec2 stepSize = waterCellSize();
    if (frame.waterOptics.y > 0.0)
        stepSize = min(stepSize, vec2(regionalWater()?max(.16,2.*footprint):.35));
    vec2 dx = vec2(stepSize.x * 0.5, 0);
    vec2 dz = vec2(0, stepSize.y * 0.5);
    float sx = (waterHeight(xz + dx) - waterHeight(xz - dx)) / stepSize.x;
    float sz = (waterHeight(xz + dz) - waterHeight(xz - dz)) / stepSize.y;
    return normalize(vec3(-sx, 1, -sz));
}

bool poolInterval(vec3 eye, vec3 ray, float limit, out float start, out float end) {
    start = 0.0;
    end = limit;
    vec3 lower = frame.waterMinimum.xyz;
    vec3 upper = frame.waterMaximum.xyz + vec3(0, frame.waterScatter.w + 0.0001, 0);
    for (int axis = 0; axis < 3; ++axis) {
        if (abs(ray[axis]) < 1e-6) {
            if (eye[axis] < lower[axis] || eye[axis] > upper[axis])
                return false;
        } else {
            float a = (lower[axis] - eye[axis]) / ray[axis];
            float b = (upper[axis] - eye[axis]) / ray[axis];
            start = max(start, min(a, b));
            end = min(end, max(a, b));
        }
    }
    return end > start;
}

float signedSurface(vec3 point) {
    float field = point.y - waterHeight(point.xz);
    if(regionalWater()){
        vec2 p=point.xz;
        float range=distance(frame.cameraPosition.xz,p);
        if(range>90.)return field;
        Breaker b=lastBreaker;
        if(b.curl<.24 || abs(b.d)>4.7)return field;
        // Beyond about 50 m the hollow is thinner than the ray step and only
        // aliases into a bead chain; keep the solid crest there.
        float shell=breakerShell(field,b.d,b.curl,field+b.relief,p.x,p.y,frame.waterOptics.z);
        return mix(shell,field,smoothstep(45.,90.,range));
    }
    if (!beachBreak()) return field;
    return rollerField(field,point.x,point.y-frame.waterMaximum.y,point.z-frame.waterFloor[0].x,
        frame.waterOptics.z,frame.waterFloor[0].y);
}

float frothGrain(vec2 p);

// Sample the same three-dimensional field from every view direction.
// A single planar projection stretches into stripes when looking along it.
float frothCloud(vec3 p) {
    vec2 offset = vec2(13,71);
    vec2 cell = p.xy+floor(p.z)*offset;
    return mix(frothGrain(cell),frothGrain(cell+offset),smoothstep(0.0,1.0,fract(p.z)));
}

// Integrate a fan of water thrown by the lip. The first sheet goes up
// and forward, then disperses under gravity. Later droplets are slower.
float impactSpray(float x, float d, float y, float age) {
    if (age < -.05 || age > 1.65) return .0;
    float flight = max(.0,age+.05);
    float impulse = 5.16+.72*sin(1.39*x)+.54*sin(3.7*x+.8)+.32*sin(9.1*x);
    float top = .67+flight*(impulse-4.905*flight);
    float along = d-plungeFoot(x,.0)-.74*flight;
    float spread = .34+flight*1.48;
    float s = (along-.33*y)/spread;
    float sheet = smoothstep(-.53,.08,top-y)*(1.0-smoothstep(.14,1.0,abs(s)));
    float fan = smoothstep(-.4,.6,top-y)*(1.0-smoothstep(.25,1.0,abs(s+.75)*.52));
    return (1.23*sheet+.43*fan)*smoothstep(.0,.14,flight)
        *smoothstep(-.23,.21,y)*(1.0-smoothstep(.75,1.63,flight));
}

float surfaceCrossing(vec3 eye, vec3 ray, float start, float end, out float mist, out float sprayScatter) {
    mist = 0.0;
    sprayScatter = 0.0;
    float plane = frame.waterMaximum.y;
    float amplitude = frame.waterScatter.w;
    if (amplitude < 0.0001) {
        if (abs(ray.y) < 1e-6)
            return -1;
        float t = (plane - eye.y) / ray.y;
        return t >= start - 0.0002 && t < end ? max(t, 0) : -1;
    }

    if (abs(ray.y) > 1e-6) {
        float first = (plane - amplitude - eye.y) / ray.y;
        float last = (plane + amplitude - eye.y) / ray.y;
        start = max(start, min(first, last));
        end = min(end, max(first, last));
    }
    if (end <= start)
        return -1;
    float lo = start;
    float field = signedSurface(eye+ray*lo);
    bool wet = field < 0.0;
    // Resolve thin lips near the observer, then grow the step into the distance.
    bool surf = beachBreak();
    bool region=regionalWater();
    for (int i = 1; i <= (surf ? 78 : (region ? 70 : 10)); ++i) {
        float hi = mix(start, end, float(i) / 10.0);
        if(region && !surf){
            // Thin lips require sub-metre steps in front of the camera.
            vec3 at=eye+ray*lo;
            Breaker b=lo<90. && at.y<7. && at.y> -2.5 ? (lastBreakerAt==at.xz ? lastBreaker : breakerAt(at.xz)) : Breaker(0.,0.,0.,9.,0.,0.,0.,1.);
            float d=abs(b.d);
            float stride=max(.23+.012*lo,abs(field)/(.59+abs(ray.y)));
            if(b.curl>.2 && d<6.5)
                stride=max(.069+.0026*lo,min(max(.0,d-3.5)*.62,.74));
            else if(lo>40.)stride=max(stride,.135*lo);
            else stride=max(stride,.49+.028*lo);
            hi=i==70 ? end : min(end,lo+stride);
        }
        if (surf) {
            vec3 here = eye+ray*lo;
            float z = here.z-frame.waterFloor[0].x;
            float stride = max(.32+.086*lo,abs(field)*.64);
            if (z > -47.0 && z < 9.0) {
                float clock = frame.waterOptics.z;
                float along = crestOffset(here.x,z,clock);
                float d = abs(along);
                // Approach the thin shell from either side. Inside the barrel
                // the air gap is a better step estimate than camera distance.
                float away = max(0.0,d-3.6)*.59;
                float nearStep = max(.034+.0018*lo,abs(field)*.62);
                float localStep = max(away,min(nearStep,.86+max(here.y-plane-4.0,0.0)*.5));
                stride = min(stride,localStep);
                if (!wet && d < 7.0 && lo < 85.0 && here.y-plane < (frame.waterFloor[0].y < .0 ? 5.6 : 14.6)) {
                    // Integrate on a separate distance grid. Surface steps vary
                    // with the angle of the ray and the waves in front of the
                    // strike. Reusing them as sample planes cuts visible slices
                    // through the airborne fan and can exhaust the ray budget.
                    float front = z-along;
                    float limit = min(end,lo+min(stride,.86));
                    // Front moves at most .52 m per metre along X. The
                    // strike varies by another .88 m. Bound the whole segment
                    // before sampling the narrow, fast-changing impact fan.
                    float centerAge = plungeAge(here.x,front);
                    float margin = .28*abs(ray.x)*(limit-lo+.1);
                    bool striking = centerAge+margin > -.05 && centerAge-margin < 1.65;
                    float spacing = striking ? .105+.0012*abs(eye.z-frame.waterFloor[0].x+13.0) : .38;
                    float cell = floor(lo/spacing)*spacing;
                    if (!striking && (d > 3.9 || front < -39.0 || front > -1.0 || centerAge-margin > .33))
                        cell = limit;
                    for (; cell < limit && mist < .995; cell += spacing) {
                        float stepLength = min(limit,cell+spacing)-max(lo,cell);
                        vec3 parcelPoint = eye+ray*(cell+.5*spacing);
                        float localZ = parcelPoint.z-frame.waterFloor[0].x;
                        float offset = crestOffset(parcelPoint.x,localZ,clock);
                        float age = plungeAge(parcelPoint.x,localZ-offset);
                        float radius = age < .33 ? rollerRadius(parcelPoint.x,localZ-offset,clock) : .0;
                        if (radius <= .38 && (age <= -.05 || age >= 1.65)) continue;
                        float y = parcelPoint.y-plane-boreHeight(parcelPoint.x,localZ,frame.waterFloor[0].y);
                        vec2 top = vec2(offset-.55*radius,y-2.15*radius);
                        float crown = max(0.0,1.0-dot(top*vec2(.42,1.45),top));
                        float jet = impactSpray(parcelPoint.x,offset,y,age);
                        float density = .42*crown*coastFade((radius-.38)*1.85)
                            *(1.0-smoothstep(-.08,.33,age))+jet;
                        // Keep spray attached to each parcel of air. Projecting
                        // noise at an averaged depth creates rings when separate
                        // banks of mist overlap along the sight line.
                        if (density > .001) {
                            vec3 parcel = parcelPoint-vec3(.46,.78,1.15)*clock;
                            float wisp = frothCloud(parcel*vec3(3.1,4.3,2.6));
                            float breakup = .12+.97*smoothstep(.25,.78,wisp);
                            float light = .96;
                            if (jet > .0) {
                                vec3 burst = parcelPoint;
                                burst.y -= age*(5.16-4.905*age);
                                burst.z -= age*6.3;
                                // Clumps of dense whitewater shade the lower fan.
                                float low = frothCloud(burst*vec3(2.1,2.6,1.8));
                                light = .31+.65*smoothstep(.17,2.1,y)+.48*(low-.36);
                                float spray = frothCloud(burst*vec3(8.5,4.7,7.2));
                                float beads = frothCloud(burst*vec3(26,19,23));
                                breakup = .021+1.73*smoothstep(.34,.75,.39*low+.39*spray+.22*beads);
                                light += .64*(spray-.45)+.31*(beads-.5);
                            }
                            float opacity = 1.0-exp(-.84*density*stepLength*breakup);
                            float weight = (1.0-mist)*opacity;
                            sprayScatter += weight*clamp(light,.23,1.58);
                            mist += weight;
                        }
                    }
                }
            }
            // Reserve the last steps for the far interval. A nearly parallel
            // ray can spend the entire local budget following a single ridge.
            if (i > 58) stride = max(stride,(end-lo)/float(79-i));
            hi = min(end,lo+stride);
        }
        float before = field;
        field = signedSurface(eye+ray*hi);
        if ((field < 0.0) != wet) {
            // Most short brackets are locally planar. Keep both signs for
            // the folded lip, where an unconstrained Newton step can escape.
            for (int j = 0; j < (region ? 8 : 5); ++j) {
                float fraction = clamp(before/(before-field),.14,.86);
                float middle = mix(lo,hi,fraction);
                float value = signedSurface(eye+ray*middle);
                if (abs(value)<.00018) return middle;
                if ((value < 0.0) == wet) {
                    lo = middle;
                    before = value;
                } else {
                    hi = middle;
                    field = value;
                }
            }
            return mix(lo,hi,before/(before-field));
        }
        if (hi >= end) break;
        lo = hi;
    }
    return -1;
}

vec3 waterTransmission(vec3 radiance, float distance) {
    vec3 transmission = exp(-frame.waterExtinction.rgb * max(distance, 0.0));
    return radiance * transmission + frame.waterScatter.rgb * (1.0 - transmission);
}

bool sceneGap(vec3 point, out vec2 screen, out float gap) {
    vec4 clip = frame.viewProjection * vec4(point, 1.0);
    if (clip.w <= frame.clip.x)
        return false;
    screen = clip.xy / clip.w * 0.5 + 0.5;
    if (any(lessThanEqual(screen, vec2(0))) || any(greaterThanEqual(screen, vec2(1))))
        return false;
    float depth = textureLod(sceneDepth, screen, 0).r;
    float opaque = frame.clip.x * frame.clip.y / mix(frame.clip.y, frame.clip.x, depth);
    gap = clip.w - opaque;
    return true;
}

// Keep the existing pool offset for large basins and preserve nearby detail in small vessels.
float waterRayBias() {
    vec2 span = frame.waterMaximum.xz - frame.waterMinimum.xz;
    return clamp(min(span.x, span.y) * 0.028, 0.001, 0.025);
}

float waterSceneRay(vec3 origin, vec3 ray, float limit, bool wet, out vec2 hit, out float distance) {
    float firstStep = waterRayBias() * 0.48;
    if (limit <= firstStep * 2.08)
        return 0.0;
    vec2 coord;
    float previousGap;
    float previous = firstStep;
    if (!sceneGap(origin + ray * previous, coord, previousGap))
        return 0.0;
    const int steps = 20;
    for (int i = 1; i <= steps; ++i) {
        float f = float(i) / float(steps);
        float t = mix(firstStep, limit, f * f);
        float gap;
        if (!sceneGap(origin + ray * t, coord, gap))
            break;
        if (gap >= 0.0 && previousGap < 0.0) {
            float lo = previous;
            float hi = t;
            for (int j = 0; j < 6; ++j) {
                float mid = (lo + hi) * 0.5;
                float middleGap;
                vec2 middleCoord;
                if (!sceneGap(origin + ray * mid, middleCoord, middleGap))
                    return 0.0;
                if (middleGap < 0.0)
                    lo = mid;
                else
                    hi = mid;
            }
            if (!sceneGap(origin + ray * hi, hit, gap))
                return 0.0;
            float depth = textureLod(sceneDepth, hit, 0).r;
            if (depth >= 1.0)
                return 0.0;
            vec3 receiver = worldAt(hit, depth);
            bool overBasin = all(greaterThanEqual(receiver.xz, frame.waterMinimum.xz - vec2(0.025)))
                && all(lessThanEqual(receiver.xz, frame.waterMaximum.xz + vec2(0.025)));
            float side = signedSurface(receiver);
            if ((wet && (!overBasin || side > 0.012)) || (!wet && overBasin && side < -0.012))
                return 0.0;
            // Depth discontinuities can create false crossings at silhouettes.
            float error = length(receiver - (origin + hi * ray));
            distance = hi;
            float margin = min(min(hit.x, 1.0 - hit.x), min(hit.y, 1.0 - hit.y));
            float confidence = 1.0 - smoothstep(0.018, 0.062 + hi * 0.006, error);
            return confidence * smoothstep(0.012, 0.18, margin);
        }
        previous = t;
        previousGap = gap;
    }
    return 0.0;
}

// Find the chart receiver even if the ray travels nearly horizontally.
// Predict the next distance from the vertical gap, then bracket a sign
// change. A sloping bottom can meet a shallow ray well off screen.
bool chartReceiver(vec3 origin, vec3 ray, inout float travel) {
    float gap = origin.y-seabed(origin.xz).x;
    if (gap <= 0.0 || travel <= 0.0) return false;
    float lo = .0;
    float descent = max(.16,-ray.y);
    for (int i=0;i<14;++i) {
        float stepLength = min(1.15*gap/descent, max(1.0,1.42*gap)+.24*lo);
        float hi = min(travel,lo+max(.012,stepLength));
        vec3 pos = origin+hi*ray;
        float next = pos.y-seabed(pos.xz).x;
        if (abs(next)<.008) {
            travel = hi;
            return true;
        }
        if (next < .0) {
            for (int j=0;j<5;++j) {
                float t = mix(lo,hi,clamp(gap/(gap-next),.10,.90));
                vec3 mid = origin+t*ray;
                float d = mid.y-seabed(mid.xz).x;
                if (abs(d)<.008) {
                    travel = t;
                    return true;
                }
                if (d > .0) { lo=t; gap=d; }
                else { hi=t; next=d; }
            }
            travel = mix(lo,hi,gap/(gap-next));
            return true;
        }
        if (hi >= travel || pos.y > frame.waterMaximum.y+frame.waterScatter.w) break;
        descent = clamp((gap-next)/(hi-lo),.12,1.7);
        gap = next;
        lo = hi;
    }
    return false;
}

vec3 submergedProbe(vec3 point, vec3 ray, out float travel) {
    float begin, end;
    travel = poolInterval(point, ray, frame.chartGrid.w > .5 ? 100.0 : 30.0, begin, end) ? end : 0.0;
    // Charted basins have no enclosing wall. Ocean scattering supplies
    // the radiance of the open water, and the chart supplies the bottom.
    if (frame.chartGrid.w > .5) return vec3(0);
    for (uint i = 1; i < frame.waterProbe.y; ++i) {
        vec2 left = frame.waterFloor[i - 1].xy;
        vec2 right = frame.waterFloor[i].xy;
        float slope = (right.y - left.y) / (right.x - left.x);
        float denominator = ray.y - slope * ray.x;
        if (denominator >= -1e-6)
            continue;
        float t = (left.y + slope * (point.x - left.x) - point.y) / denominator;
        float x = point.x + ray.x * t;
        if (t > 0.0 && t < travel && x >= left.x && x <= right.x)
            travel = t;
    }
    vec3 center = vec3((frame.waterMinimum.x + frame.waterMaximum.x) * 0.5,
        frame.waterMaximum.y - 0.18, (frame.waterMinimum.z + frame.waterMaximum.z) * 0.5);
    vec3 receiver = point + ray * travel;
    vec3 direction = receiver - center;
    vec3 baked = textureLod(textures[nonuniformEXT(frame.waterProbe.x)],
        sphereUv(dot(direction, direction) > 1e-6 ? normalize(direction) : ray), 0.0).rgb;
    vec2 coord;
    float gap;
    if (travel > 0.0 && sceneGap(receiver, coord, gap)) {
        // Use the visible receiver only if its depth lies on this wall or floor.
        float edge = min(min(coord.x, 1.0 - coord.x), min(coord.y, 1.0 - coord.y));
        float agreement = (1.0 - smoothstep(0.008, 0.045, abs(gap))) * smoothstep(0.025, 0.18, edge);
        baked = mix(baked, textureLod(sceneColor, coord, 0.0).rgb, agreement);
    }
    return baked;
}

vec3 litPoolReceiver(vec4 hdr, vec3 position) {
    if (frame.waterExtinction.w < 0.5 || frame.waterScatter.w < 0.0001 || hdr.a < 0.001
        || frame.toLight.y < 0.1 || position.y >= stillLevel(position.xz)
        || any(lessThan(position.xz, frame.waterMinimum.xz)) || any(greaterThan(position.xz, frame.waterMaximum.xz)))
        return hdr.rgb;
    float depth = stillLevel(position.xz) - position.y;
    vec3 reverse = -refract(-frame.toLight.xyz, vec3(0, 1, 0), 1.0 / frame.waterMaximum.w);
    vec2 entry = position.xz + reverse.xz * (depth / max(reverse.y, 0.1));
    if (any(lessThan(entry, frame.waterMinimum.xz)) || any(greaterThan(entry, frame.waterMaximum.xz)))
        return hdr.rgb;
    vec2 stride = frame.chartGrid.w > .5 ? vec2(.32) : waterCellSize();
    vec3 n = waterNormal(entry,0.);
    float divergence = (waterNormal(entry + vec2(stride.x, 0),0.).x - n.x) / stride.x
        + (waterNormal(entry + vec2(0, stride.y),0.).z - n.z) / stride.y;
    float focus = clamp(1.0 / max(0.35, 1.0 + divergence * depth * 0.68), 0.65, 2.2);
    // Scene alpha stores the already shadowed direct-light fraction.
    return hdr.rgb * (1.0 + hdr.a * (focus - 1.0) * exp(-depth * 0.25));
}

// Shallow tapered vessels have a known optical receiver. Search that receiver first
// and fade to the actual surface behind the unrefracted pixel where depth disagrees.
vec3 shallowTransmission(vec3 crossing, vec3 ray, vec3 fallback) {
    vec3 lower = frame.waterMinimum.xyz;
    vec3 upper = frame.waterMaximum.xyz;
    float height = upper.y - lower.y;
    float wallSlope = frame.waterOptics.x / height;
    vec2 inset = vec2(wallSlope * (upper.y - crossing.y));
    vec2 left = crossing.xz - lower.xz - inset;
    vec2 right = upper.xz - crossing.xz - inset;
    vec2 leftVelocity = -ray.xz - wallSlope * ray.y;
    vec2 rightVelocity = ray.xz - wallSlope * ray.y;
    float travel = ray.y < -1e-5 ? max(0.0, (lower.y - crossing.y) / ray.y) : 30.0;
    for (int axis = 0; axis < 2; ++axis) {
        if (leftVelocity[axis] > 1e-5)
            travel = min(travel, max(0.0, left[axis] / leftVelocity[axis]));
        if (rightVelocity[axis] > 1e-5)
            travel = min(travel, max(0.0, right[axis] / rightVelocity[axis]));
    }
    vec3 target = crossing + ray * travel;
    vec2 hit;
    float gap;
    if (sceneGap(target, hit, gap)) {
        float depth = textureLod(sceneDepth, hit, 0).r;
        vec3 receiver = worldAt(hit, depth);
        float error = length(receiver - target);
        float margin = min(min(hit.x, 1.0 - hit.x), min(hit.y, 1.0 - hit.y));
        float confidence = (1.0 - smoothstep(height * 0.07, height * 0.36, error))
            * smoothstep(0.004, 0.05, margin);
        if (confidence > 0.0 && depth < 0.999999) {
            vec4 hdr = textureLod(sceneColor, hit, 0);
            hdr.a = abs(hdr.a);
            fallback = mix(fallback, litPoolReceiver(hdr, receiver), confidence);
        }
    }
    return waterTransmission(fallback, travel);
}

uvec4 frothSeeds(vec2 cell);
vec4 waterCorners(vec2 cell) {
    if(regionalWater()) return vec4(frothSeeds(cell))*(1./4294967296.);
    // Hash the four corners together, then interpolate in world space.
    vec4 corners = vec4(cell.x, cell.x+1.0, cell.x, cell.x+1.0)
        + vec4(cell.y, cell.y, cell.y+1.0, cell.y+1.0) * 113.0;
    vec4 hash = fract(corners * .1031);
    hash *= hash + 33.33;
    return fract(hash * (hash + hash));
}

// Analytic derivatives of smooth value noise. Rotate each octave into its
// own wind direction, then bring slopes back to world coordinates.
vec2 windSlope(vec2 p, vec2 direction, vec2 scale, float travel) {
    mat2 basis = mat2(direction, vec2(-direction.y, direction.x));
    vec2 q = (p * basis) * scale - vec2(travel, 0.0);
    vec4 h = waterCorners(floor(q));
    vec2 f = fract(q);
    vec2 t = f * f * (3.0 - 2.0 * f);
    vec2 slope = mix(h.yz - h.xx, h.ww - h.zy, t.yx) * (6.0 * f * (1.0 - f));
    return basis * (slope * scale);
}

vec2 oceanChop(vec2 p, float range, float time) {
    vec2 slope = .17 * (1.0 - smoothstep(110.0, 420.0, range))
        * windSlope(p, vec2(.6,.8), vec2(.52,.28), time * .91);
    if (range < 80.0)
        slope += 0.058 * (1.0 - smoothstep(33.0, 80.0, range))
            * windSlope(p, vec2(.8,.6), vec2(1.65,.81), time * 1.75);
    if (range < 34.0)
        slope += 0.014 * (1.0 - smoothstep(9.0, 34.0, range))
            * windSlope(p, vec2(.28,.96), vec2(4.6,2.7), time * 2.9);
    if (range < 12.0)
        slope += 0.0037 * (1.0 - smoothstep(3.0, 12.0, range))
            * windSlope(p, vec2(.96,-.28), vec2(12.5,7.4), time * 4.2);
    return slope * min(1.0, frame.waterOptics.y * 5.0);
}

float foamNoise(vec2 p) {
    vec4 hash = waterCorners(floor(p));
    vec2 local = fract(p);
    local = local * local * (3.0 - 2.0 * local);
    return mix(mix(hash.x,hash.y,local.x), mix(hash.z,hash.w,local.x), local.y);
}

// Four independent cell seeds. Keep the coordinates integral even when a
// millimetre-scale pattern has advected hundreds of metres across the chart.
uvec4 frothSeeds(vec2 cell) {
    uvec2 c = uvec2(ivec2(cell));
    uvec4 k = (c.x+uvec4(0,1,0,1))*0x8da6b343u ^ (c.y+uvec4(0,0,1,1))*0xd8163841u;
    k = (k ^ (k >> 16u))*0x7feb352du;
    k = (k ^ (k >> 15u))*0x846ca68bu;
    return k ^ (k >> 16u);
}

float frothGrain(vec2 p) {
    vec4 seeds = vec4(frothSeeds(floor(p)))*(1.0/4294967296.0);
    vec2 f = fract(p);
    return mix(mix(seeds.x,seeds.y,f.x),mix(seeds.z,seeds.w,f.x),f.y);
}

// Resolve rounded pockets of open water within the raft. Centers stay
// within .21 cells of the lattice and radii under .29, so four suffice.
// Return the fraction of dark interior and the sunlit side of the film.
vec2 foamPockets(vec2 p, float footprint) {
    uvec4 h = frothSeeds(floor(p));
    vec4 x = fract(p.x)-vec4(0,1,0,1)-.42*(vec4(h&255u)/255.0-.5);
    vec4 y = fract(p.y)-vec4(0,0,1,1)-.42*(vec4((h>>8u)&255u)/255.0-.5);
    vec4 s = vec4(h>>16u)/65535.0;
    vec4 radius = .055+.232*s*s;
    float aa = clamp(footprint*.59,.024,.21);
    vec4 d = sqrt(x*x+y*y)-radius;
    vec4 disk = 1.0-smoothstep(-aa,aa,d);
    vec4 rim = (1.0-smoothstep(.013,.05+aa,abs(d)))*clamp(.43+(x-y)*2.4,0.0,1.0);
    return vec2(dot(disk,vec4(1)),dot(rim,vec4(1)));
}

// Interference along the diverging bow waves and aerated water astern.
// Perturb the optical slope only, leaving buoyancy and contact tests unchanged.
float hullTrails(vec2 p, float time, inout vec2 slope) {
    float coverage = 0.0;
    for (int i = 0; i < 4; ++i) {
        vec3 shape = frame.trailShapes[i].xyz;
        if (shape.z <= 0.0) break;
        vec4 axis = frame.trailAxes[i];
        vec2 local = p - axis.xy;
        vec2 side = vec2(-axis.w, axis.z);
        float aft = -dot(axis.zw, local);
        float across = dot(side, local);
        if (aft < 0.0 || aft > shape.y || abs(across) > shape.x * 2.0 + aft * .42) continue;
        float fade = shape.z * smoothstep(0.0,shape.x,aft) * (1.0 - smoothstep(.32,1.0,aft/shape.y));
        float churn = foamNoise(p * 1.6 + time * .56);
        float fine = foamNoise(p * 9.7 - time * .85 + churn * 2.3);
        float edge = abs(across) - (.35 * shape.x + aft * .34) + (churn-.5)*1.1;
        float width = .52 + aft * .075;
        float wing = 1.0 - smoothstep(.0,width,abs(edge));
        float stern = smoothstep(4.0,6.4,aft/shape.x)
            * (1.0 - smoothstep(.35,1.0,abs(across)/(shape.x + .068*aft)));
        float crest = cos(edge*4.7 + churn);
        slope += fade * ((side * sign(across) + .34 * axis.zw) * (.19 * crest * wing)
            + vec2(churn-.5,fine-.5) * .31 * (wing+stern));
        float froth = smoothstep(.22,.78,.54*fine+.46*churn);
        coverage = max(coverage,fade * froth * min(1.0,wing + .88*stern));
    }
    return clamp(coverage,0.0,1.0);
}

// A reflected ray frequently points behind the camera. Integrate a coarse
// version of the actual weather layer there instead of sampling a blank sky.
vec3 marineSky(vec3 sky, vec3 point, vec3 direction) {
    float scale = weatherScale();
    vec3 origin = point/scale;
    float low = frame.atmosphere.z/scale;
    float high = frame.atmosphere.w/scale;
    float begin = max(.0,(low-origin.y)/direction.y);
    float end = min(480.0,(high-origin.y)/direction.y);
    if (begin >= end) return sky;
    float width = (end-begin)*.25;
    vec3 wind = vec3(frame.cloudClock.x,0,frame.cloudClock.y)/scale;
    float integral = .0;
    for (int i=0;i<4;++i) {
        float d = begin+width*(.5+float(i));
        vec3 samplePos = origin+direction*d+wind;
        integral += cloudDensity(samplePos,low,high,width)*width;
    }
    float forward = pow(max(.0,dot(frame.toLight.xyz,direction)),8.0);
    vec3 illumination = frame.radiance.rgb*vec3(.125,.146,.178)*(.94+1.41*forward);
    return mix(sky,illumination,marineVisibility(.5*(begin+end))*(1.0-exp(-integral)));
}

vec3 surfaceRadiance(vec3 direction,vec3 point) {
    if (frame.waterOptics.y > 0.0 && frame.cameraPosition.w > .5 && frame.cameraPosition.w < 1.5
            && frame.waterProbe.z == frame.environmentSlots[1].z) {
        vec3 sky = sampleSky(normalize(vec3(direction.x, max(.035,direction.y),direction.z))).rgb;
        sky += frame.radiance.rgb * pow(max(0.0,dot(direction,frame.toLight.xyz)), 600.0) * 1.8;
        if (frame.atmosphere.x > .5 && direction.y > .0) {
            if (frame.chartGrid.w > .5) return marineSky(sky,point,direction);
            vec4 screen = frame.viewProjection * vec4(direction,0);
            if (screen.w > .001) {
                vec2 q = .5 + .5 * screen.xy / screen.w;
                vec2 margin = min(q,1.0-q);
                float weight = smoothstep(.0,.11,min(margin.x,margin.y));
                vec4 layer = textureLod(clouds,clamp(q,vec2(0),vec2(1)),0);
                sky = mix(sky,sky*(1.0-layer.a)+layer.rgb,weight);
            }
        }
        return sky;
    }
    return textureLod(textures[nonuniformEXT(frame.waterProbe.z)], sphereUv(direction), 0).rgb;
}

// World-space sediment and entrained air use different flow fields. The
// compact support of each grain stays inside its cell during tumbling.
vec3 particleLight(vec3 eye, vec3 ray, float travel, float density,
                   float extinction, bool air) {
    vec3 settings = frame.waterSplashControls.yzw;
    if (settings.x <= .0 || density < .005) return vec3(0);
    float clock = settings.z;
    float scale = air ? 7.2 : 4.8;
    vec3 current = air ? vec3(.046,.24,.19) : vec3(.062,-.017,.034);
    vec3 drift = current*clock + sin(vec3(.49,.74,.36)*clock)*vec3(.07,.027,.11);
    vec3 p = (eye-drift)*scale;
    vec3 cell = floor(p);
    vec3 stepDir = mix(vec3(-1),vec3(1),greaterThanEqual(ray,vec3(0)));
    vec3 dt = 1.0/max(abs(ray),vec3(.00001));
    vec3 next = (stepDir*(cell-p)+max(stepDir,vec3(0)))*dt;
    vec3 light = vec3(0);
    float limit = min(13.0,travel*scale);
    float pixel = 1.24/float(textureSize(sceneColor,0).y);
    float occupancy = clamp(.53*settings.x*density,0.0,1.0);
    for (int i=0;i<24;++i) {
        vec3 h = fract((cell+vec3(31,17,29))*vec3(.1031,.11369,.13787));
        h += dot(h,h.yzx+19.19);
        vec3 r = fract((h.xxy+h.yzz)*h.zyx);
        float seed = fract(dot(r,vec3(13.3,41.7,19.1)));
        if (seed < occupancy) {
            vec3 tumble = sin(cell.yzx*1.91+clock*(.52+1.17*r.z)+r*6.28);
            vec3 offset = cell+.215+.57*r+.118*tumble-p;
            float t = dot(offset,ray);
            vec3 delta = offset-t*ray;
            float dist2 = dot(delta,delta);
            if (t > .28 && t < limit && dist2 < .009) {
                // Size is independent of position in the cell. Small grains
                // dominate, with occasional larger fragments in suspension.
                float grain = fract(dot(r,vec3(43.7,19.3,89.1)));
                float size = (air ? .006+.024*grain*grain : .003+.016*grain*grain*grain)*settings.y;
                // Finite pixel aperture and close-focus blur conserve the
                // projected energy of tiny particles as they leave focus.
                float blur = t*pixel+.012*(1.0-smoothstep(.35,1.85,t));
                float radius = sqrt(size*size+blur*blur);
                float weight = size*size/(radius*radius);
                float fade = smoothstep(.28,1.12,t)*(1.0-smoothstep(6.0,13.0,t))
                    * exp(-extinction*t/scale)*weight;
                float d = sqrt(dist2)/radius;
                if (air) {
                    // Light catches the top of a rising, flattened bubble.
                    // Only a narrow part of the rim faces the light.
                    float vertical = delta.y/radius;
                    float ellipse = sqrt(d*d+(.42+.35*tumble.y)*vertical*vertical);
                    // Bound the deformation outside the bubble too. A signed
                    // radius there would turn distant pixels into bright glints.
                    ellipse *= 1.0+.13*clamp(vertical,-1.0,1.0)*tumble.x;
                    float sun = -dot(delta,frame.toLight.xyz)/radius;
                    float rim = 1.0-smoothstep(.02,.32,abs(ellipse-.70));
                    float spark = pow(clamp(sun+.24,.0,1.0),4.0)*(1.0-smoothstep(.44,.96,ellipse));
                    float sheen = .036*rim+.24*rim*max(.0,sun)+.81*spark;
                    light += vec3(.68,.91,.97)*fade*sheen;
                } else {
                    // Flakes turn broadside in the current and catch the sun.
                    vec3 axis = normalize(tumble+vec3(.0001));
                    float along = dot(delta,axis)/radius;
                    float shape = sqrt(max(0.0,d*d-.81*along*along));
                    shape *= 1.0+.19*clamp(along,-1.0,1.0)*tumble.z;
                    float eddy = sin(dot(cell,vec3(.42,.31,.29))+clock*.39);
                    fade *= .76+.38*eddy;
                    float glint = pow(abs(dot(axis,frame.toLight.xyz)),6.0);
                    vec3 tint = mix(vec3(.94,.76,.46),vec3(.58,.87,.93),r.y);
                    light += tint*(.095+.46*glint)*fade*(1.0-smoothstep(.16,1.12,shape));
                }
            }
        }
        float edge = min(next.x,min(next.y,next.z));
        if (edge >= limit) break;
        vec3 mask = step(next,vec3(edge));
        cell += mask*stepDir;
        next += mask*dt;
    }
    return light;
}

// A breaker leaves an aerated wake below and behind the falling sheet.
// A local impact adds a short radial plume even away from the beach.
float airFraction(vec3 pos, float time) {
    float depth = stillLevel(pos.xz)-pos.y;
    float air = 0.0;
    float z = pos.z-frame.waterFloor[0].x;
    if (beachBreak() && z > -45.0 && z < 10.0) {
        float d = crestOffset(pos.x,z,time);
        float radius = rollerRadius(pos.x,z-d,time);
        float top = boreHeight(pos.x,z,frame.waterFloor[0].y);
        float behind = 1.82*radius-d;
        float trail = smoothstep(-1.55,.55,behind)*(1.0-smoothstep(1.2,10.0,behind));
        float age = plungeAge(pos.x,z-d);
        float s = d-plungeFoot(pos.x,age);
        float entrained = plungeEnergy(age)*smoothstep(-10.0,-2.0,s)*(1.0-smoothstep(.1,2.3,s));
        float column = max(.0,depth+top);
        air = trail*smoothstep(.1,.92,radius)*smoothstep(-25.0,-11.0,z-d)*exp(-column*.86)
            +1.72*entrained*exp(-column*(1.27-.84*smoothstep(.0,.88,age)));
    }
    if (frame.waterOptics.w > .0) {
        float age = frame.waterSplash.w;
        vec2 delta = pos.xz-frame.waterSplash.xz;
        air += 1.8*frame.waterOptics.w*exp(-dot(delta,delta)/(.18+age*.8)-abs(depth)*1.6);
    }
    return min(1.0,air);
}

// ---------------------------------------------------------------------------
// River optics. A river is shaded from the live flow and foam fields rather
// than from authored colour ramps: Beer-Lambert absorption, single scattering
// from suspended flour and entrained air, Lambertian foam lit by the same sun
// and sky irradiance as the terrain, and textures advected by the velocity.

// Same nine coefficient irradiance as basic.frag, so foam and rock agree.
vec3 waterIrradiance(vec3 n) {
    float basis[9] = float[](0.282095, 0.488603*n.x, 0.488603*n.y, 0.488603*n.z, 1.092548*n.x*n.z,
        1.092548*n.x*n.y, 1.092548*n.y*n.z, 0.315392*(3.0*n.y*n.y-1.0), 0.546274*(n.x*n.x-n.z*n.z));
    vec3 energy = vec3(0.0);
    for (int i = 0; i < 9; ++i) energy += frame.irradiance[i].rgb * basis[i];
    return max(energy, 0.0) * frame.indirectSettings.x;
}

// Clear snowmelt with dissolved organics (per metre). Pure water absorbs red
// strongly; the extra blue loss comes from humic matter and keeps the deep
// colour green rather than swimming-pool cyan.
const vec3 riverAbsorption = vec3(.46,.082,.1);
// Glacial flour scatters nearly white light, slightly favouring short waves.
vec3 riverScattering(float silt) { return mix(vec3(.05,.06,.065),vec3(1.6,1.75,1.85),silt); }

// Value noise and its analytic gradient.
vec3 noiseGrad(vec2 p) {
    vec4 h = waterCorners(floor(p));
    vec2 f = fract(p);
    vec2 u = f*f*(3.0-2.0*f);
    vec2 du = 6.0*f*(1.0-f);
    float v = mix(mix(h.x,h.y,u.x),mix(h.z,h.w,u.x),u.y);
    vec2 g = du*vec2(mix(h.y-h.x,h.w-h.z,u.y), mix(h.z-h.x,h.w-h.y,u.x));
    return vec3(v,g);
}

// Cellular foam: a film network around open holes of mixed size. Returns the
// film thickness in [0,1]. Holes nucleate at random sites and grow until the
// raft tears, so thin foam (low density) shows large holes and isolated
// strands while dense foam is closed. footprint is metres per pixel in q.
float foamFilm(vec2 q, float density, float footprint, out float thickness) {
    // Distance to the nearest hole centre, in units of that hole's own size,
    // summed over three scales. Low values are open water. The level set at
    // the (1-density) quantile keeps the mean coverage equal to the density.
    float field = 0.0;
    float weight = 0.0;
    float scale = 1.0;
    float amp = 1.0;
    float blur = 0.0;
    for (int o = 0; o < 3; ++o) {
        vec2 x = q*scale;
        vec2 cell = floor(x);
        vec2 f = fract(x);
        float nearest = 8.0;
        for (int j = -1; j <= 1; ++j)
        for (int i = -1; i <= 1; ++i) {
            vec2 c = cell+vec2(i,j);
            uvec4 h = frothSeeds(c+vec2(17*o,31*o));
            vec2 site = vec2(i,j)+vec2(h.xy&1023u)/1023.0*.9+.05;
            float r = .45+.55*float(h.z&1023u)/1023.0;
            nearest = min(nearest, length(site-f)/r);
        }
        float px = footprint*scale;
        // An unresolved octave contributes its mean.
        float resolved = 1.0-smoothstep(.2,.7,px);
        field += amp*mix(.62,min(nearest,1.3),resolved);
        blur += amp*px;
        weight += amp;
        scale *= 2.9;
        amp *= .5;
    }
    field /= weight;
    blur /= weight;
    // Approximate quantile of the field: roughly uniform over [.3,.95].
    float level = mix(.95,.3,density);
    float aa = .03+.6*blur;
    // Height of the raft above its tearing level, in field units.
    thickness = clamp((field-level)/.25,0.0,1.0);
    float cover = smoothstep(level-aa,level+aa,field);
    // Bubble scale texture: small open cells inside the raft and loose
    // bubbles drifting just beyond its edge.
    float px = footprint*24.0;
    if (px < .8) {
        vec2 x = q*24.0;
        uvec4 h = frothSeeds(floor(x));
        vec2 c = fract(x)-(vec2(h.xy&1023u)/1023.0*.6+.2);
        float r = .12+.3*float(h.z&1023u)/1023.0;
        float bubble = 1.0-smoothstep(r-.08-px,r+px,length(c));
        float resolved = 1.0-smoothstep(.3,.8,px);
        cover = mix(cover, cover*(1.0-.55*bubble*(1.0-thickness)), resolved);
        cover = max(cover, resolved*bubble*(1.0-smoothstep(.0,.09,level-field))*.9);
        thickness *= 1.0-.3*bubble*resolved;
    }
    return cover;
}

// Sun visibility at a point of the river surface. The material pass knows
// shadowing only on the bed, so follow the refracted sun ray down to the bed
// and read the shadow where it lands. Occluders above the water shade both.
float surfaceSun(vec3 crossing, float vertical, float fallback) {
    vec3 sunDown = refract(-frame.toLight.xyz, vec3(0,1,0), 1.0/frame.waterMaximum.w);
    vec3 bed = crossing+sunDown*(vertical/max(.2,-sunDown.y));
    vec2 screen; float gap;
    if (!sceneGap(bed,screen,gap)) return fallback;
    float trust = 1.0-smoothstep(.3,1.5,abs(gap));
    return mix(fallback,abs(textureLod(sceneColor,screen,0).a),trust);
}

// Two offset phases of a flow-advected texture. Phase starts vary in space so
// the reset never happens everywhere at once.
void flowPhases(vec2 p, vec2 flow, float t, float period, out vec2 a, out vec2 b, out float wb) {
    float offset = foamNoise(p*.017+vec2(3.1,7.7));
    float c = fract(t/period+offset);
    float d = fract(c+.5);
    a = p-flow*c*period;
    b = p-flow*d*period+vec2(41.3,17.9);
    wb = abs(2.0*c-1.0);
}

// Two layers of material coordinates carried by the simulated flow (see
// foamAge). Outside the live tile the mean current extrapolates them.
void carriedCoords(vec2 p, vec2 flow, float t, out vec2 a, out vec2 b, out float wb) {
    float off = foamOffset(p.x,p.y);
    float age0 = foamAge(off,t,0), age1 = foamAge(off,t,1);
    vec2 d0 = -flow*age0*foamCycle, d1 = -flow*age1*foamCycle;
    if (reachChannels() >= 4) { d0 = detailReach(p,2,d0); d1 = detailReach(p,3,d1); }
    a = p+d0;
    b = p+d1+vec2(41.3,17.9);
    wb = sin(pi*age1); wb *= wb;
}

// Ripple slope advected with the current. Faster, more turbulent water has
// more short-wave energy; the slope saturates near the breaking limit.
vec2 riverRipples(vec2 p, vec2 flow, float t, float agitation, float footprint) {
    float speed = length(flow);
    vec2 a, b; float wb;
    carriedCoords(p, flow, t, a, b, wb);
    vec2 slope = vec2(0);
    // Standing waves and boils: wavelength near 2 pi v^2/g, a few metres
    // in rapids, steepest where the flow is aerated.
    float stand = .16*smoothstep(.8,3.,speed)+.28*agitation;
    if (stand > .0 && footprint < .6) {
        vec2 g = mix(noiseGrad(a*.38+vec2(9.1,3.3)).yz, noiseGrad(b*.38+vec2(1.7,6.2)).yz, wb);
        slope += stand*(1.0-smoothstep(.2,.6,footprint))*g;
    }
    float scale = 1.3;
    float amp = .06+.17*smoothstep(.2,3.2,speed)+.4*agitation;
    for (int o = 0; o < 5; ++o) {
        float fade = 1.0-smoothstep(.12,.45,footprint*scale);
        if (fade <= 0.0) break;
        // Rotating absolute coordinates into a varying flow frame would shear
        // the pattern by kilometres per radian; the advection alone supplies
        // the downstream elongation.
        vec2 qa = a*scale+float(o)*vec2(5.3,1.7);
        vec2 qb = b*scale+float(o)*vec2(2.9,8.1);
        vec2 g = mix(noiseGrad(qa).yz, noiseGrad(qb).yz, wb);
        slope += amp*fade*g*.55;
        scale *= 2.3;
        amp *= .62;
    }
    // Two-phase blending lowers variance; restore it.
    return slope*inversesqrt(1.0-2.0*wb*(1.0-wb));
}

// Wet band on rock and bank above the river line: thin running film plus the
// splash zone, which grows with the local aeration.
// Reflectance of an air | oil | substrate stack for three wavelengths: a
// two-beam amplitude sum with the film's own phase, averaged over a spread
// of thickness so unresolved films do not alias. Thick films lose
// coherence and reflect like a plain dielectric.
vec3 oilInterference(float cosine, float oil, float under, out float cosT) {
    const float nOil = 1.47;
    float sinT = sqrt(max(0.,1.-cosine*cosine))/nOil;
    cosT = sqrt(max(0.,1.-sinT*sinT));
    float rs = (cosine-nOil*cosT)/(cosine+nOil*cosT);
    float rp = (nOil*cosine-cosT)/(nOil*cosine+cosT);
    float r1 = -sqrt(.5*(rs*rs+rp*rp));
    float r2 = (nOil-under)/(nOil+under);
    vec3 lambda = vec3(.650e-6,.532e-6,.450e-6);
    vec3 phase = 12.566371*nOil*oil*cosT/lambda;
    vec3 coherence = exp(-.5*(.18*phase)*(.18*phase));
    vec3 film = r1*r1+r2*r2+2.*r1*r2*cos(phase)*coherence;
    return film/(1.+r1*r1*r2*r2);
}

// Liquid too thin to resolve as a surface: rain films, shallow puddles in
// the micro relief and oil on ground. The live tile gives the mean depth
// per cell; standing water gathers in the hollows below it, so coverage
// grows with depth. Wet soil darkens as water fills its pores (Lekner and
// Dorf); a free surface adds a mirror reflection; oil adds interference
// colours over water and a dark stain where it soaks into dry ground.
vec3 groundFilm(vec3 color, vec3 point, vec3 view, float travel) {
    if (!regionalWater() || reachChannels() < 5 || travel > 160.0) return color;
    // Warp the lookup by a fraction of a cell: fronts and stains follow the
    // unresolved litter and soil, not the solver's grid lines.
    vec2 warp = vec2(foamNoise(point.xz*.83+1.7), foamNoise(point.zx*.83-4.1)) - .5;
    warp += .4*(vec2(foamNoise(point.xz*2.9), foamNoise(point.zx*2.9+9.)) - .5);
    vec2 film = liquidFilm(point.xz + 1.1*warp);
    float oil = film.x, water = film.y;
    if (water < 1.5e-4 && oil < 2e-8) return color;
    // A resolved surface above this point is shaded by the march instead.
    float surface = waterHeight(point.xz);
    if (surface > point.y + .015 && water > .012) return color;
    // The solver's bed has no boulders: a rock top standing out of resolved
    // water is wetted by splash at most, never covered by the cell's depth.
    if (water > .004) water = min(water, max(0.0, surface - point.y + .002));
    if (water < 1.5e-4 && oil < 2e-8) return color;
    vec2 p = point.xz;
    float relief = .62*foamNoise(p*.32) + .28*foamNoise(p*.77+3.1) + .1*foamNoise(p*1.7-5.3);
    float damp = smoothstep(1.5e-4, .0015, water);
    float pool = smoothstep(.45, .6, relief + 18.*(water-.008)) * smoothstep(.0015, .006, water);
    float cosine = clamp(-view.y, .02, 1.);
    vec3 up = vec3(0,1,0);
    // Fine wind ripple on the open water only.
    vec2 tilt = .012*vec2(foamNoise(p*5.1+frame.waterOptics.z*.7)-.5, foamNoise(p.yx*4.7-frame.waterOptics.z*.6)-.5);
    vec3 n = normalize(vec3(-tilt.x, 1., -tilt.y));
    vec3 sky = surfaceRadiance(reflect(view, n), point);
    float fres = .02 + .98*pow(max(1.-cosine, 0.), 5.);
    vec3 wet = mix(color, color*vec3(.5,.52,.56), damp);
    vec3 refl = vec3(fres);
    // Sub-cell soak-in: the stain breaks up at its edge.
    oil *= smoothstep(.15, .75, .55*foamNoise(p*1.9+7.) + .45*foamNoise(p*5.3-2.) + 6e3*oil - .25);
    if (oil > 2e-8) {
        float cosT;
        vec3 thin = oilInterference(cosine, oil, water > .004 ? 1.333 : 1.62, cosT);
        float onWater = smoothstep(.6e-3, .004, water);
        // On wet ground the film floats in sheets; on dry soil it soaks in
        // and leaves a dark, glossy stain.
        refl = mix(refl, thin, smoothstep(2e-8,1.5e-7,oil)*max(onWater, .5));
        vec3 transmit = exp(-vec3(2.2e3,5.5e3,1.4e4)*oil*2./max(.2,cosT));
        wet *= mix(vec3(1.), transmit, .85) * mix(.35, 1., onWater*(1.-smoothstep(1e-5,1e-4,oil)));
        pool = max(pool, smoothstep(5e-6, 6e-5, oil)*.8);
    }
    // Damp soil is rough: only a weak sheen. Standing water is a mirror.
    vec3 sheen = wet*(1.-refl*pool) + sky*refl*mix(.06*damp, 1., pool);
    return mix(color, sheen, max(max(damp, pool), smoothstep(2e-6, 2e-5, oil)));
}

vec3 wettedShore(vec3 color, vec3 point, vec3 view, float travel) {
    if (!regionalWater() || travel > 90.0 || view.y > .6) return color;
    float still = stillLevel(point.xz);
    float above0 = point.y-still;
    if (above0 < -.6 || above0 > 1.6) return color;
    float h = waterHeight(point.xz);
    float above = point.y-h;
    if (above < -.02 || above > 1.4) return color;
    vec2 live = detailReach(point.xz,1,vec2(0));
    float splash = clamp(live.y,0.0,1.0);
    float speed = length(riverFlow(point.xz));
    float band = .1+.16*smoothstep(.4,3.0,speed)+.7*splash;
    float edge = .8*(foamNoise(point.xz*7.0+point.y*3.0)-.5)*band;
    float wet = 1.0-smoothstep(.0,band+.02,above+edge);
    if (wet <= 0.0) return color;
    // Water fills the micro-pores: albedo falls by about half and a smooth
    // specular film appears (Lekner and Dorf).
    // Without the receiver normal, reflect about the vertical rock face mean:
    // a grazing view sees the sky in the film, a steep view mostly the rock.
    vec3 bounce = normalize(vec3(-view.x,abs(view.y)+.25,-view.z));
    float fres = .02+.98*pow(1.0-clamp(abs(view.y)+.25,0.0,1.0),5.0);
    vec3 sky = surfaceRadiance(bounce,point);
    vec3 dark = color*vec3(.42,.44,.47);
    float film = smoothstep(.0,.35,wet)*(1.0-smoothstep(.0,band*.4+.01,above));
    return mix(color, dark+sky*(.035+.25*fres*film), wet);
}

// Ripple marks are fixed in the sediment. The light network travels over them.
vec3 sandLight(vec3 pos) {
    vec2 p = pos.xz;
    float depth = max(0.0, stillLevel(pos.xz)-pos.y);
    float time = frame.waterOptics.z;
    float warp = foamNoise(p*.78) + .23*foamNoise(p*3.1);
    float shoal = foamNoise(p*.19+warp*.38);
    float ridges = sin(dot(p,vec2(7.8,27.0))+10.0*warp+shoal*16.0)
        *smoothstep(.17,.81,shoal);
    float grain = foamNoise(p*68.0);
    float tone = .42 + .39*foamNoise(p*4.7) + .19*grain + .118*ridges + .44*shoal;
    vec2 q = p * 1.7 + frame.toLight.xz*depth;
    vec2 bend = vec2(foamNoise(q + time*.47),foamNoise(q.yx - time*.36));
    float lace = abs(foamNoise(q*1.9 + bend*1.45 + time*.16)-.5);
    float focus = 1.0 + .66*(1.0-smoothstep(.0,.105,lace))*smoothstep(.12,1.4,depth)
        * exp(-.076*depth)*(.44+.85*foamNoise(q*.49-time*.18));
    return vec3(.38,.36,.24)*tone*focus*exp(-vec3(.24,.085,.061)*depth);
}

vec3 oceanPath(vec3 color, vec3 origin, vec3 ray, float travel, bool grains, float materialWeight) {
    if (frame.chartGrid.w < .5) return waterTransmission(color,travel);
    float time = frame.waterOptics.z;
    vec3 mid = origin + ray * min(travel*.5,5.0);
    vec2 bed = seabed(mid.xz);
    float depth = max(0.0,stillLevel(mid.xz)-mid.y);
    float silt = clamp(bed.y + .23*exp(-max(0.0,mid.y-bed.x)*.8)
        + .21*(foamNoise(mid.xz*.24+time*.016)-.5),0.0,1.0);
    // Integrate the local plume along the view path, including a denser
    // boundary layer where the current entrains sediment off the bottom.
    float concentration = 0.0;
    float bubbles = 0.0;
    for (int i=0;i<4;++i) {
        vec3 at = origin+ray*(min(20.0,travel)*(.125+.25*float(i)));
        vec2 sampleBed = seabed(at.xz);
        vec2 flow = at.xz*.16+at.y*vec2(.087,-.13)-vec2(.026,.013)*time;
        float plume = .71*foamNoise(flow)+.29*foamNoise(flow.yx*3.4+time*.042);
        if (grains) {
            vec3 nearPoint = origin+ray*(min(travel,4.0)*(.125+.25*float(i)));
            bubbles += .25*airFraction(nearPoint,time);
        }
        concentration += .25*clamp(sampleBed.y*(.71+.63*plume)
            + .22*exp(-max(0.0,at.y-sampleBed.x)*1.4),0.0,1.0);
    }
    silt = mix(silt,concentration,.84);
    vec3 coeff = frame.waterExtinction.rgb * mix(vec3(.29,.17,.13),vec3(1.82,2.67,3.92),silt*silt);
    vec3 tr = exp(-coeff*travel);
    // In opaque water most of the returned light comes from nearby.
    // Evaluate it at the optical centroid rather than the distant bottom.
    float meanPath = min(travel*.5,1.0/max(.01,coeff.g));
    depth = max(0.0,stillLevel(origin.xz)-origin.y-ray.y*meanPath);
    vec3 down = exp(-depth*vec3(.23,.092,.072)*(1.0+silt));
    vec3 tint = mix(frame.waterScatter.rgb,vec3(.113,.136,.066),smoothstep(.17,.94,silt));
    // Trace toward the refracted sun. Attenuate each sample on its path
    // back to the eye so deep opaque water only picks up nearby shafts.
    vec3 sunRay = -refract(-frame.toLight.xyz,vec3(0,1,0),1.0/frame.waterMaximum.w);
    vec2 sunlight = sunRay.xz/max(.42,sunRay.y);
    float shafts = 0.0;
    float weights = .0001;
    int steps = grains ? 9 : 3;
    float segment = min(travel,min(22.0,2.8/coeff.g))/float(steps);
    for (int i=0;i<steps;++i) {
        float path = segment*(float(i)+.5);
        vec3 samplePos = origin+ray*path;
        vec2 top = samplePos.xz+(stillLevel(samplePos.xz)-samplePos.y)*sunlight;
        vec2 projected = top*vec2(.79,.34)-time*vec2(.069,.15);
        float aperture = foamNoise(projected);
        if (grains) aperture = .68*aperture+.32*foamNoise(projected*3.1+.33*aperture+time*.27);
        float w = exp(-coeff.g*path);
        shafts += w*smoothstep(.41,.78,aperture);
        weights += w;
    }
    shafts /= weights;
    float sun = max(0.0,dot(ray,sunRay));
    float phase = pow(sun,10.0);
    vec3 haze = tint * down * (.61 + .41*ray.y + .84*phase
        + (grains ? 1.1+2.1*phase : .22)*shafts);
    if (!grains && ray.y<.0) {
        // With a short mean free path the visible sediment is lit just below
        // the entry point. Preserve daylight even when looking straight down.
        float murk = smoothstep(.32,.91,silt);
        vec2 film = origin.xz-vec2(.064,.039)*time;
        vec2 shear = vec2(foamNoise(film*.87),foamNoise(film.yx*1.23))-.5;
        vec2 plume = film + .72*shear + .09*foamNoise(film*4.1+shear);
        float scattering = .59+.29*foamNoise(plume*.74)
            +.17*foamNoise(plume*vec2(3.5,1.4))+.09*foamNoise(plume*11.7);
        haze = mix(haze,vec3(.106,.151,.081)*down*scattering*(.84+.17*shafts),murk);
    }
    vec3 endPoint = origin+ray*travel;
    if (abs(endPoint.y-seabed(endPoint.xz).x)<.08) {
        vec3 fallback = sandLight(endPoint);
        // Keep resolved PBR albedo, normals and occlusion on direct dives.
        // Off-screen reflection/refraction probes use the chart substitute.
        // For a direct view the receiver has already been shaded by the
        // material pass. Apply one downward light path before the return
        // path above. The clear basin transmits substantially more daylight.
        vec3 loss = mix(vec3(.159,.045,.033),vec3(.275,.125,.106),silt*silt);
        vec3 incident = exp(-max(.0,stillLevel(endPoint.xz)-endPoint.y)*loss);
        float sunPool = mix(.80,1.69,shafts);
        vec3 shaded = color*incident*sunPool;
        color = grains ? mix(fallback*sunPool,shaded,.84) : mix(fallback,shaded,materialWeight);
    }
    vec3 result = color * tr + haze * (1.0-tr);
    if (grains) {
        vec3 localLight = exp(-max(.0,stillLevel(origin.xz)-origin.y)*vec3(.21,.092,.072)*(1.0+silt));
        float diffuse = .52+.78*shafts;
        if (ray.y > .0)
            result += down*vec3(.12,.25,.26)*ray.y*ray.y*(.4+shafts)*(1.0-tr);
        vec3 dust = particleLight(origin,ray,travel,.28+1.37*silt,coeff.g,false);
        result += dust*localLight*diffuse;
        if (bubbles > .003) {
            vec2 flow = (origin+ray*min(1.0,travel*.5)).xz;
            float turbulence = foamNoise(flow*2.3+origin.y*.94-vec2(.22,.63)*time);
            vec3 column = origin + ray*min(1.45,travel*.58);
            vec3 rising = column-vec3(.046,.27,.19)*time;
            float cloud = frothCloud(rising*3.4+.94*turbulence);
            float floc = frothCloud(rising*14.0+cloud*1.36);
            float plume = smoothstep(.27,.78,.38*turbulence+.45*cloud+.17*floc);
            float veil = 1.0-exp(-bubbles*min(3.0,travel)*(.10+1.53*plume));
            result = mix(result,vec3(.21,.42,.45)*localLight*diffuse,veil);
            result += particleLight(origin,ray,travel,3.5*bubbles,coeff.g,true)*localLight;
        }
    }
    return result;
}

// A draining film over exposed chart triangles. Reconstruct the last swash
// from the same clock as buoyancy, so seeking a replay never needs screen
// history. Restrict it to the floor, leaving props and distant dunes dry.
vec3 drainedSand(vec3 color, vec3 point, vec3 view) {
    float z = point.z-frame.waterFloor[0].x;
    float y = point.y-frame.waterMaximum.y;
    if (z < -18.0 || z > 32.0 || y < -.65 || y > 9.5 || view.y >= 0.0)
        return color;
    float age = frame.waterFloor[0].y;
    if (y > .86 && age > 34.0) return color;
    vec2 p = point.xz;
    float bed = seabed(p).x;
    float ground = 1.0-smoothstep(.007,.032,abs(point.y-bed));
    if (ground <= .0) return color;
    float depth = frame.waterMaximum.y-bed;
    float t = frame.waterOptics.z;
    float grain = frothGrain(p*39.0);
    float clearance = y+.043*(foamNoise(p*5.8)-.5)+.014*(grain-.5);
    float moisture = .0;
    float line = .0;
    for (int i=0;i<5;++i) {
        float lag = float(i)*(.29+.154*float(i));
        float h = coastLevel(.0,p.x,z,t-lag,depth,age-lag)-clearance;
        float sheet = smoothstep(-.048,.037,h);
        moisture = max(moisture,sheet*exp(-lag*.35));
        line = max(line,(1.0-smoothstep(.0,.036,abs(h)))*exp(-lag*1.5));
    }
    if (moisture+line < .001) return color;
    vec2 slope = vec2(seabed(p+vec2(.24,0)).x-seabed(p-vec2(.24,0)).x,
                      seabed(p+vec2(0,.24)).x-seabed(p-vec2(0,.24)).x)/.48;
    slope += .042*vec2(grain-.5,foamNoise(p*9.7)-.5);
    vec3 n = normalize(vec3(-slope.x,1.0,-slope.y));
    vec3 bounce = reflect(view,n);
    float cosine = clamp(-dot(view,n),.0,1.0);
    float film = moisture*(.68+.32*grain);
    float reflectance = .021+.93*pow(max(1.0-cosine,0.0),5.0);
    vec3 sky = surfaceRadiance(bounce,point);
    vec3 wet = mix(color*vec3(.48,.43,.39),sky,reflectance);
    vec3 result = mix(color,wet,film*ground);
    float flecks = smoothstep(.53,.81,.6*grain+.4*foamNoise(p*vec2(14.0,4.5)));
    return mix(result,vec3(.83,.91,.90),.77*line*flecks*ground);
}

vec3 applyWater(vec3 base, float depth) {
    vec3 eye = frame.cameraPosition.xyz;
    vec3 opaque = worldAt(uv, depth);
    vec3 delta = opaque - eye;
    float limit = length(delta);
    vec3 ray = delta / max(limit, 1e-6);
    float start, end;
    if (depth < .999999) base = groundFilm(wettedShore(base, opaque, ray, limit), opaque, ray, limit);
    if (!poolInterval(eye, ray, limit, start, end))
        return base;
    bool startsWet = signedSurface(eye + ray * (start + 0.0001)) < 0.0;
    float mist, sprayScatter;
    float crossAt = surfaceCrossing(eye, ray, start, end, mist, sprayScatter);
    vec3 sprayLight = vec3(.76,.87,.92)*(.82+.36*max(0.0,dot(ray,frame.toLight.xyz)));
    sprayLight *= sprayScatter/max(mist,1e-6);
    if (crossAt < 0) {
        if (!startsWet) {
            if (beachBreak() && depth < .999999)
                base = drainedSand(base,opaque,ray);
            return mix(base,sprayLight,mist);
        }
        vec4 raw = textureLod(sceneColor, uv, 0);
        raw.a = abs(raw.a);
        vec3 caustic = litPoolReceiver(raw, opaque) - raw.rgb;
        return oceanPath(base + caustic, eye+ray*start, ray, end-start, true,1.0);
    }

    vec3 crossing = eye + ray * crossAt;
    // The height field drives the large waves. Unresolved capillary waves only change the optical normal.
    vec2 p = crossing.xz;
    bool localWater=regionalWater();
    vec2 datum=localWater?waterLayer(p,2):vec2(0,1);
    // Distant fragments need a sky reflection and haze, not a second set
    // of underwater/foam ray marches. Blend into the same approximation.
    float horizon=0.;
    vec3 distant=vec3(0.);
    if(horizon>0.){
        vec3 water=mix(vec3(.031,.105,.102),vec3(.017,.074,.119),datum.y);
        float fres=.025+.85*pow(1.-clamp(abs(ray.y),0.,1.),5.);
        distant=mix(water,surfaceRadiance(reflect(ray,vec3(0,1,0)),crossing),fres);
        distant=mix(distant,vec3(.34,.50,.63),1.-exp(-.00041*crossAt));
        if(horizon>=1.)return distant;
    }
    vec2 flow=localWater?riverFlow(p):vec2(0);
    float speed=length(flow);
    float rapids=smoothstep(.28,2.35,speed);
    float channel=max(1.-smoothstep(.032,.078,datum.y),
                      smoothstep(.06,.55,speed)*(1.-smoothstep(.08,.18,datum.y)));
    float head=frame.waterMaximum.y+datum.x;
    float time = frame.windHistory.x;
    bool ocean = frame.waterOptics.y > 0.0;
    vec2 ripple;
    if (ocean) {
        float clock = frame.waterOptics.z;
        float gust = foamNoise(p*.084-vec2(.037,.091)*clock);
        ripple = oceanChop(p, crossAt, clock)*(.42+.95*gust);
        if(localWater){
            float breeze=length(frame.waterFloor[1].xy)*(.057+.069*regionalFront(p.x,p.y,clock));
            ripple*=.17+.82*datum.y*breeze+.46*rapids;
            ripple*=1.-.58*channel;
            if(channel>0.){
                float px=crossAt/(float(textureSize(sceneColor,0).y)*max(.08,abs(ray.y)));
                float aer=riverAir(p);
                ripple=mix(ripple,riverRipples(p,flow,frame.waterOptics.z,aer,px),channel);
            }
            // An oil film's surface elasticity damps capillary ripples
            // ("oil on troubled waters"): slicks look glassy.
            ripple*=1.-.8*smoothstep(1e-7,1e-5,liquidFilm(p).x);
        }
    } else {
        vec2 a = vec2(8.0, 5.1), b = vec2(-4.2, 10.1), c = vec2(13.3, -9.6);
        float fade = 0.75 * exp(-crossAt * 0.065) * smoothstep(0.012, 0.16, abs(ray.y));
        ripple = fade * (a * (0.0017 * cos(dot(p, a) - time * 3.5))
            + b * (0.0013 * cos(dot(p, b) - time * 4.0))
            + c * (0.0005 * cos(dot(p, c) + time * 4.8)));
    }
    if (frame.chartGrid.w > .5 && crossAt < 15.0) {
        float wind = foamNoise(p*.68 + time*.21);
        ripple += .00165 * windSlope(p,vec2(.8,.6),vec2(25.0,11.0),time*5.4)
            * (1.0-smoothstep(2.0,10.0,crossAt)) * (.35+wind);
        float footprint = crossAt/(float(textureSize(sceneColor,0).y)*max(.16,abs(ray.y)));
        if (footprint < .008)
            ripple += .00049*windSlope(p,vec2(.96,.28),vec2(64,29),time*10.2)
                * (1.0-smoothstep(.002,.008,footprint))*(.24+wind);
    }
    float wakeFoam = 0.0;
    if (frame.trailShapes[0].z > 0.0)
        wakeFoam = hullTrails(p, frame.waterOptics.z, ripple);
    vec3 surface = vec3(0,1,0);
    bool folded = false;
    float roller = 0.0;
    float aeratedLip = 0.0;
    float shellRadius = 0.0;
    float whitewater = 0.0;
    float surge = 0.0;
    if (beachBreak()) {
        float z = p.y-frame.waterFloor[0].x;
        float t = frame.waterOptics.z;
        float d = crestOffset(p.x,z,t);
        float radius = rollerRadius(p.x,z-d,t);
        surge = boreHeight(p.x,z,frame.waterFloor[0].y);
        float age = plungeAge(p.x,z-d);
        float s = d-plungeFoot(p.x,age);
        if (age > -.16 && age < 3.1) {
            float spread = foamNoise(p*vec2(2.6,1.71)-vec2(.14,3.2)*t);
            float edge = s+.95*(spread-.5);
            whitewater = smoothstep(-.16,.085,age)*(1.0-smoothstep(.56,3.1,age))
                *smoothstep(-11.2,-2.0,edge)*(1.0-smoothstep(.49,2.24,edge));
            ripple *= 1.0+1.55*whitewater;
        }
        if (radius > .12 && abs(d) < 4.1) {
            // A tetrahedron samples all three gradient axes with four field
            // evaluations. Do not also evaluate the planar normal on the lip.
            const vec2 k = vec2(1,-1);
            float eps = clamp(.001*crossAt,.012,.055);
            vec3 grad = k.xyy*signedSurface(crossing+eps*k.xyy)
                      + k.yyx*signedSurface(crossing+eps*k.yyx)
                      + k.yxy*signedSurface(crossing+eps*k.yxy)
                      + k.xxx*signedSurface(crossing+eps*k.xxx);
            folded = dot(grad,grad)>1e-9;
            if (folded) surface = normalize(grad);
            shellRadius = radius*(1.0-coastFade((age+.03)*2.24));
            float edgeHeight = radius*(1.02+lipDrop(p.x,z-d,t));
            float fromLip = crossing.y-frame.waterMaximum.y-surge-edgeHeight;
            aeratedLip = smoothstep(.27,1.08,radius)*smoothstep(.76,1.48,d/radius)
                *(1.0-smoothstep(.05,.81,abs(fromLip)/radius));
            roller = smoothstep(.18,1.05,radius)*(1.0-smoothstep(1.5,4.1,abs(d)))
                *smoothstep(.48,1.92,(crossing.y-frame.waterMaximum.y-surge)/radius);
        }
    }
    float breaker=0.;
    float seaFoam=0.;
    float waveTime=frame.waterOptics.z;
    if(localWater && datum.y>.18){
        Breaker b=breakerAt(p);
        float H=b.h0>0.?swellHeightAt(b.h0,b.depth):0.;
        float broken=swellRamp(.95,1.3,b.q);
        float d=b.d;
        float celerity=b.wavelength/swellPeriod;
        breaker=smoothstep(.15,.9,H)*swellRamp(.8,1.,b.q)*(1.-smoothstep(1.,3.+H,abs(d)));
        // Roller: the turbulent front of a broken wave, from the crest down
        // its face. Behind it the foam decays with time since it passed.
        float roller=broken*smoothstep(-.5-.2*H,.1,d)*(1.-smoothstep(.06*b.wavelength,.06*b.wavelength+1.+H,d));
        float age=d<0. ? -d/max(.5,celerity) : 0.;
        float trail=d<0. ? broken*exp(-age/4.5) : 0.;
        // Spilling: whitewater starts on the crest as the ratio nears one.
        float spill=swellRamp(.84,1.,b.q)*(1.-broken)*exp(-d*d/(.02*b.wavelength*b.wavelength+.3))
            *smoothstep(.3*H,.75*H,crossing.y-head+.45*H);
        // Plunge: the lip lands about two radii ahead of the crest.
        float splash=b.curl>.05 ? smoothstep(.2,.7,b.curl)*exp(-sq((d-2.2*b.curl)/(.7*b.curl+.2))) : 0.;
        // A fresh break whitens the whole crest. Shoreward the bores lose
        // energy and the roller breaks into sections and patches.
        float sections=.6*foamNoise(p*.031+vec2(.011,-.017)*waveTime)+.4*foamNoise(p*.093-vec2(.023,.031)*waveTime);
        float decay=swellRamp(1.1,1.9,b.q);
        roller*=mix(1.,smoothstep(.3,.68,sections),decay);
        trail*=mix(1.,smoothstep(.22,.62,sections),.5+.5*decay);
        // Residual lace over the whole surf zone.
        float lace=.3*swellRamp(1.,1.9,b.q)*smoothstep(.35,.75,foamNoise(p*.06+vec2(.019,.007)*waveTime));
        seaFoam=clamp(max(max(roller,.9*trail),max(spill,splash))+lace*(1.-roller),0.,1.)
            *smoothstep(.12,.45,H);
        if(b.curl>.23 && abs(d)<4.7 && crossAt<90.){
            float e=clamp(.0011*crossAt,.019,.097);
            vec3 a=vec3(e,0,0);
            vec3 slope=vec3(signedSurface(crossing+a)-signedSurface(crossing-a),
              signedSurface(crossing+a.yxz)-signedSurface(crossing-a.yxz),
              signedSurface(crossing+a.yzx)-signedSurface(crossing-a.yzx));
            if(length(slope)>.0001){surface=normalize(slope);folded=true;}
        }
    }
    // Filter the height-field normal to the pixel footprint, so distant
    // waves average into the right roughness rather than sparkling.
    if (!folded) surface = waterNormal(p,crossAt/(float(textureSize(sceneColor,0).y)*max(.05,abs(ray.y))));
    // Supply slope variation on the vertical face as well as the horizontal sea.
    vec3 capillary = vec3(ripple.x,0,ripple.y);
    if ((beachBreak() || breaker>.01) && abs(surface.y)<.94) {
        vec2 face = vec2(p.x+.35*p.y,crossing.y+frame.waterOptics.z*1.8);
        capillary = mix(capillary,vec3(oceanChop(face,crossAt,frame.waterOptics.z),0.0),
            1.0-smoothstep(.35,.94,abs(surface.y)));
    }
    vec3 normal = normalize(surface - capillary) * (startsWet ? -1.0 : 1.0);
    if (dot(ray, normal) >= 0.0)
        normal = surface * (startsWet ? -1.0 : 1.0);
    float eta = startsWet ? frame.waterMaximum.w : 1.0 / frame.waterMaximum.w;
    vec3 refracted = refract(ray, normal, eta);
    vec3 reflected = reflect(ray, normal);
    float cosine = clamp(dot(-ray, normal), 0, 1);
    float fresnel = 1.0;
    bool refracts = dot(refracted, refracted) > 1e-6;
    if (refracts) {
        float c = abs(dot(refracted, normal));
        float rs = (eta * cosine - c) / max(eta * cosine + c, 1e-6);
        float rp = (cosine - eta * c) / max(cosine + eta * c, 1e-6);
        fresnel = (rs * rs + rp * rp) * 0.5;
    }

    // Reflection and transmission swap media when diving. Shade each
    // medium once so both directions see the same chart and PBR receivers.
    vec3 airRay = startsWet ? refracted : reflected;
    vec3 waterRay = startsWet ? reflected : refracted;
    float bias = waterRayBias();
    float trace = ocean ? 1.0-smoothstep(30.0,68.0,crossAt) : 1.0;
    vec2 hit;
    float travel;
    vec3 airLight = vec3(.0);
    if (!startsWet || refracts) {
        airLight = surfaceRadiance(airRay,crossing);
        float confidence = trace > .0 ? trace*waterSceneRay(crossing+airRay*bias,airRay,18.0,
            false,hit,travel) : .0;
        if (confidence > .0)
            airLight = mix(airLight,textureLod(sceneColor,hit,0).rgb,confidence);
    }
    vec3 waterLight = vec3(.0);
    if (!startsWet && refracts && frame.waterOptics.x > .0) {
        waterLight = shallowTransmission(crossing,waterRay,base);
    } else if (startsWet || refracts) {
        float probeDistance;
        vec3 probe = submergedProbe(crossing,waterRay,probeDistance);
        bool charted = frame.chartGrid.w > .5;
        bool bedHit = charted && chartReceiver(crossing,waterRay,probeDistance);
        // The chart already describes the bed. Search only in front of
        // it for a closer prop. A screen-space trace can end at 18 metres
        // while the bottom remains visible well beyond that distance.
        float limitWet = min(18.0,probeDistance+(bedHit ? -.08 : .8*bias));
        float confidence = trace > .0 ? trace*waterSceneRay(crossing+waterRay*bias,waterRay,limitWet,
            true,hit,travel) : .0;
        if (charted) {
            float resolved = .0;
            if (bedHit) {
                // Reproject the physical intersection itself. Losing the
                // screen-space trace must not cut a ring into a deep basin.
                vec3 floorPoint = crossing+waterRay*probeDistance;
                vec2 screen;
                float gap;
                if (sceneGap(floorPoint,screen,gap)) {
                    vec2 margin = min(screen,1.0-screen);
                    float aperture = .035+.004*probeDistance;
                    float visible = 1.0-smoothstep(aperture,aperture*3.0,abs(gap));
                    resolved = visible*smoothstep(.01,.15,min(margin.x,margin.y))
                        *mix(.56,.23,smoothstep(2.0,21.0,probeDistance));
                    probe = textureLod(sceneColor,screen,0).rgb;
                }
            }
            if (confidence > .0) {
                float distanceToHit = travel+bias;
                vec3 receiver = crossing+waterRay*distanceToHit;
                float separation = receiver.y-seabed(receiver.xz).x;
                float coverage = confidence*smoothstep(.08,.19,separation)
                    *(1.0-smoothstep(14.0,18.0,distanceToHit));
                if (coverage > .0) {
                    probe = mix(probe,textureLod(sceneColor,hit,0).rgb,coverage);
                    probeDistance = mix(probeDistance,distanceToHit,coverage);
                    resolved = mix(resolved,1.0,coverage);
                }
            }
            waterLight = oceanPath(probe,crossing,waterRay,probeDistance,false,resolved);
            if (!startsWet && shellRadius > .0) {
                // Light reaches the inside of the curling sheet through
                // its thin roof. Approximate the path between the concentric
                // surfaces of the roller, including longer oblique paths.
                float mu = clamp(dot(-normal,waterRay),.0,1.0);
                float inner = .86*shellRadius;
                float thickness = sqrt(inner*inner*mu*mu+.606*shellRadius*shellRadius)-inner*mu;
                float roof = smoothstep(.15,1.12,(crossing.y-frame.waterMaximum.y-surge)/shellRadius)
                    *smoothstep(-.24,.63,waterRay.y)*smoothstep(.0,.38,shellRadius);
                vec3 daylight = frame.radiance.rgb*vec3(.033,.105,.14);
                waterLight += roof*daylight*exp(-thickness*vec3(1.5,.91,.68));
            }
        } else {
            waterLight = waterTransmission(probe,probeDistance);
            if (confidence > .0) {
                vec4 hdr = textureLod(sceneColor,hit,0);
                hdr.a = abs(hdr.a);
                vec3 receiver = worldAt(hit, textureLod(sceneDepth,hit,0).r);
                vec3 lit = waterTransmission(litPoolReceiver(hdr,receiver),travel+bias);
                waterLight = mix(waterLight,lit,confidence);
            }
        }
    }
    if(localWater && !startsWet){
        // Radiative transfer along the refracted path, for river and sea
        // alike; only the inherent optical properties differ. Light reaching
        // the bed has crossed the column once on the way down.
        float vertical=max(.0,(limit-crossAt)*abs(ray.y));
        // The chart is the bathymetry. Where the rendered terrain lies well
        // below it (or is absent) the bed is chart sand at chart depth.
        // Blend gradually: a hard switch draws a visible line wherever the
        // two disagree by the threshold.
        float open=depth>.999999 ? 1. : smoothstep(.6,2.5,seabed(opaque.xz).x-opaque.y);
        vertical=mix(vertical,max(.3,head-seabed(p).x),open);
        float cosT=max(.25,abs(refracted.y));
        float path=vertical/cosT;
        float aer=mix(seaFoam,riverAir(p),channel);
        float silt=clamp(seabed(p).y,0.,1.);
        // Rivers: snowmelt with humic matter and glacial flour, whose
        // particles scatter mostly forward (backscatter ratio about 3%).
        // Sea: Smith and Baker pure water with a little phytoplankton, and
        // molecular backscatter that makes deep water blue. Bubbles entrained
        // under whitewater backscatter strongly in both.
        vec3 a=mix(vec3(.45,.07,.048)+.25*silt*vec3(.02,.03,.09),riverAbsorption,channel);
        vec3 particles=mix(vec3(.03,.035,.04)+silt*vec3(.6,.62,.6),
                           riverScattering(clamp(.08+.45*smoothstep(.4,.8,silt),0.,1.)),channel);
        // Entrained bubbles scatter strongly at all wavelengths: aerated
        // rapids are milky to well below the foam, not clear glass.
        vec3 bubbles=mix(aer*aer*aer*1.3,9.*pow(aer,1.6),channel)*vec3(1);
        vec3 bb=vec3(.0004,.0011,.0026)+mix(.018,.03,channel)*particles+.3*bubbles;
        vec3 sigT=a+particles+bubbles;
        float sunVis=surfaceSun(crossing,vertical,1.);
        vec3 sunE=frame.radiance.rgb*max(0.,frame.toLight.y)*mix(.3,1.,sunVis);
        vec3 skyE=waterIrradiance(vec3(0,1,0));
        // Gordon's irradiance reflectance R = .33 bb/(a+bb) and the diffuse
        // attenuation Kd = (a+bb)/mu_d with mu_d about .8. A finite column
        // returns the fraction 1-exp(-2 Kd D); the rest reaches the bed.
        vec3 kd=(a+bb)/.8;
        vec3 R=.33*bb/(a+bb);
        vec3 down=(sunE+skyE)*.98;
        vec3 inscatter=down*R/pi*(1.0-exp(-2.0*kd*vertical));
        // Beyond the rendered terrain the bed is sand of the chart's colour.
        vec3 floorColor=mix(max(base,vec3(0)),mix(vec3(.46,.41,.31),vec3(.2,.19,.13),silt)*down/pi,open);
        // Forward scattered light still images the bed, slightly blurred.
        vec3 bed=floorColor*exp(-kd*vertical)*exp(-(a+bb+.25*particles+bubbles)*path);
        waterLight=bed+inscatter;
    }
    vec3 reflectance = vec3(startsWet ? 1.0-fresnel : fresnel);
    float oil = (!startsWet && localWater) ? liquidFilm(p).x : 0.;
    if (oil > 1e-9) {
        // Thin-film interference in air | oil | water (or wet ground):
        // two-beam amplitude sum with the film's own phase, averaged over a
        // spread of thickness so unresolved films do not alias. Thick films
        // lose coherence and become an opaque brown-black layer.
        float cosT;
        vec3 film = oilInterference(cosine, oil, liquidFilm(p).y > .004 ? 1.333 : 1.62, cosT);
        float present = smoothstep(2e-8,1.5e-7,oil);
        reflectance = mix(reflectance, film, present);
        // Crude oil absorbs strongly, most of all in the blue.
        vec3 transmit = exp(-vec3(2.2e3,5.5e3,1.4e4)*oil*2./max(.2,cosT));
        waterLight *= transmit;
        waterLight += (1.-transmit)*vec3(.020,.012,.006)*(frame.radiance.rgb*max(0.,frame.toLight.y)+waterIrradiance(vec3(0,1,0)))/pi;
    }
    vec3 composite = mix(waterLight,airLight,reflectance);
    if (!startsWet && frame.chartGrid.w > .5) {
        // The sun is much smaller than a resolved pixel footprint on choppy
        // water. Integrate a rough specular lobe for unresolved capillaries.
        vec3 sun = frame.toLight.xyz;
        float nl = max(0.0,dot(normal,sun));
        vec3 halfway = normalize(sun-ray);
        float nh = max(0.0,dot(normal,halfway));
        float alpha = mix(.048,.096,smoothstep(5.0,65.0,crossAt))+channel*(.05*rapids+.12*riverAir(p));
        float a2 = alpha*alpha;
        float denom = 1.0+(a2-1.0)*nh*nh;
        float distribution = a2/(pi*denom*denom);
        float visibility = .5/max(.05,nl*sqrt(a2+(1.0-a2)*cosine*cosine)
            +cosine*sqrt(a2+(1.0-a2)*nl*nl));
        float facetFresnel = .0204+.9796*pow(1.0-clamp(dot(sun,halfway),0.0,1.0),5.0);
        composite += frame.radiance.rgb*distribution*visibility*facetFresnel*nl;
        float mud = smoothstep(.36,.93,seabed(p).y);
        float path = smoothstep(.15,1.7,crossing.y-seabed(p).x);
        composite *= 1.0+mud*path*.68*(nl-max(0.0,sun.y));
    }
    composite = mix(composite, vec3(.64,.81,.84), wakeFoam);
    if (frame.waterOptics.w > 0.0 && !startsWet) {
        float radius = distance(p, frame.waterSplash.xz);
        float front = radius - frame.waterSplash.w * 3.8;
        if (abs(front) < 2.8) {
            float breaking = foamNoise(p * 1.8 + time * .45);
            float froth = .58 * foamNoise(p * 9.1 + breaking * 2.4) + .42 * foamNoise(p * 28.0 - time);
            float band = abs(front + 1.6 * (breaking - .5));
            float foam = (1.0 - smoothstep(.06, 1.7, band)) * smoothstep(.3,.73,froth)
                * min(1.0, frame.waterOptics.w * 7.0);
            composite = mix(composite, vec3(0.64, 0.81, 0.84), foam);
        }
    }
    // Regional water draws its foam below from simulated and breaking density.
    if (!startsWet && frame.chartGrid.w > .5 && !localWater) {
        float depthHere = head - seabed(p).x;
        float swell = frame.waterOptics.y;
        float height = (crossing.y-head-surge)/max(.01,swell);
        float steep = length(surface.xz);
        float cap = smoothstep(.28,.76,height)*smoothstep(.085,.22,steep);
        float faceWeight = smoothstep(.28,.89,steep);
        cap *= 1.0-.82*faceWeight;
        cap = max(cap,whitewater);
        cap = max(cap,max(max(.63*roller,aeratedLip),smoothstep(1.2,5.0,surge)*smoothstep(.16,.67,steep)*.72));
        if ((depthHere < 3.5 || cap > .001) && swell > .0 && crossAt < 175.0) {
            float clock = frame.waterOptics.z;
            // Advect along the crest. Use the projected pixel size to integrate
            // unresolved bubbles without blurring the whole moving foam edge.
            float pixel = crossAt / (float(textureSize(sceneColor,0).y) * max(.075,abs(dot(ray,surface))));
            vec2 q = p - vec2(.13,.38)*clock;
            float washPhase = 0.0;
            float retreat = 0.0;
            if (beachBreak() && depthHere < 3.5) {
                float d = crestOffset(p.x,p.y-frame.waterFloor[0].x,clock);
                washPhase = 1.48-.18479957*d+.34*sin(.33*p.x-.61*clock);
                // Integrate the oscillating flow. Returning water drags
                // streaks down the sand, across the advancing foam line.
                float shallow = 1.0-smoothstep(.3,3.5,depthHere);
                retreat = shallow*smoothstep(-.35,.65,-cos(washPhase));
                q.y -= shallow*(1.24*sin(washPhase)+.18*sin(2.0*washPhase));
            }
            // Cross-fade independent samples, never interpolate UV coordinates
            // across a fold or stretch a horizontal texture down a vertical lip.
            vec2 face = vec2(p.x+.27*p.y-.11*clock,crossing.y+1.6*clock);
            // Transport the fine layer with the same mean flow, but spare it
            // the stretching used for centimetre-to-metre scale strands.
            vec2 sheetUV = q;
            vec2 lipUV = face;
            face += .34*vec2(foamNoise(face*.95),foamNoise(face.yx*1.7));
            vec2 eddy = vec2(foamNoise(q*.82+clock*.11),foamNoise(q.yx*1.13-clock*.16))-.5;
            sheetUV += .095*eddy;
            lipUV += .12*(face-lipUV);
            q += eddy*.46;
            float torn = foamNoise(q*vec2(1.62,2.45));
            vec2 curl = vec2(foamNoise(q*5.4),foamNoise(q.yx*6.7+clock*.24))-.5;
            q += .087*curl;
            float streak = foamNoise(q*vec2(6.8,10.4));
            float runoff = foamNoise(q*vec2(16.2,2.1)+eddy*.8);
            streak = mix(streak,runoff,.81*retreat);
            float bubbles = mix(foamNoise(q*34.0),.5,smoothstep(.009,.034,pixel));
            torn = mix(torn,foamNoise(face*1.9),faceWeight);
            streak = mix(streak,foamNoise(face*vec2(8.1,5.4)),faceWeight);
            bubbles = mix(bubbles,foamNoise(face*28.0),faceWeight*(1.0-smoothstep(.01,.042,pixel)));
            float froth = .51*torn + .32*streak + .17*bubbles;
            float frothLight = 1.0;
            float foam = cap*smoothstep(.43,.76,froth);
            if (depthHere < 3.5) {
                float phase = shorePhase(p.x,p.y,clock,depthHere) + (torn-.5)*1.04 + .42*curl.y;
                if (beachBreak())
                    phase = washPhase+.64+(torn-.5)*.82+.33*eddy.x;
                float front = smoothstep(.54,.99,sin(phase));
                float wash = smoothstep(-.8,.95,sin(phase-1.4));
                float energy = (1.0-smoothstep(1.68,3.5,depthHere))*smoothstep(.0,.42,swell);
                float aeration = .42*front + .22*wash + .13*(1.0-smoothstep(.08,.8,depthHere));
                // Coherent holes outlast the smaller bubbles in their rims.
                float gaps = foamNoise(q*vec2(2.35,1.82)+.46*curl);
                aeration -= .39*smoothstep(.52,.88,gaps+.21*(bubbles-.5));
                aeration += retreat*(.46*runoff-.19);
                foam = max(foam,energy*(1.0-.83*faceWeight)*smoothstep(.54,.98,froth+aeration));
            }
            if (beachBreak()) {
                float film = depthHere+crossing.y-frame.waterMaximum.y;
                float fringe = 1.0-smoothstep(.015,.21,film);
                foam = max(foam,fringe*smoothstep(.21,.69,froth));
                foam = max(foam,aeratedLip*smoothstep(.18,.62,froth+.14*curl.x));
                if (whitewater > .0) {
                    vec3 swirl = vec3(p.x,crossing.y,p.y-4.85*clock);
                    float churn = frothCloud(swirl*vec3(2.9,4.6,2.3)+.53*curl.x);
                    float raft = .61*churn+.39*froth;
                    foam = max(foam,whitewater*smoothstep(.18,.53,raft));
                    composite = mix(composite,vec3(.29,.53,.54),whitewater*(.35+.51*churn));
                }
                foam = max(foam,roller*smoothstep(.34,.69,froth)*(1.0-.48*faceWeight));
                if (foam > .002) {
                    // Dense rafts scatter light at their crowns and expose
                    // green channels where the film thins during backwash.
                    float clumps = foamNoise(q*vec2(3.8,3.1)+.36*curl);
                    float thickness = .46*clumps+.32*streak+.22*torn;
                    float drain = mix(.34,.55,retreat)-.09*whitewater;
                    float holes = 1.0-smoothstep(drain-.19,drain+.05,thickness);
                    foam *= 1.0-.89*holes*(1.0-faceWeight);
                    float ndl = dot(surface,frame.toLight.xyz);
                    float diffuse = .58+.52*smoothstep(-.24,.94,ndl);
                    float relief = .66+.45*smoothstep(.28,.72,thickness);
                    frothLight = mix(diffuse*relief,1.0,faceWeight);
                }
                float shadow = .38+.62*smoothstep(-.48,.74,dot(surface,frame.toLight.xyz));
                composite *= mix(1.0,shadow,faceWeight);
            }
            foam *= 1.0-smoothstep(80.0,175.0,crossAt);
            float shade = .77+.28*streak+.17*bubbles;
            if (foam > .002 && pixel < .049) {
                // Crossfade two projections on the turning lip. Mixing UVs
                // would collapse the pattern wherever the normal changes.
                vec2 axis = vec2(.8,.6);
                mat2 rot = mat2(axis,vec2(-axis.y,axis.x));
                vec2 a = sheetUV*rot, b = lipUV*rot;
                float lace = mix(frothGrain(a*21.0),frothGrain(b*21.0),faceWeight);
                float breakup = (lace-.5)*.95+(bubbles-.5)*.48;
                if (pixel < .014) {
                    float grit = mix(frothGrain(sheetUV*57.0),frothGrain(lipUV*57.0),faceWeight);
                    breakup += (grit-.5)*.97*(1.0-smoothstep(.004,.014,pixel));
                }
                if (pixel < .006) {
                    float fizz = mix(frothGrain(a*153.0),frothGrain(b*153.0),faceWeight);
                    breakup += (fizz-.5)*.93*(1.0-smoothstep(.0015,.006,pixel));
                }
                float detail = 1.0-smoothstep(.011,.049,pixel);
                float edge = smoothstep(.31,.70,foam+breakup);
                foam = mix(foam,edge,detail*.82*smoothstep(.002,.16,foam));
                shade += detail*.46*breakup;
                if (pixel < .011) {
                    vec2 pockets = mix(foamPockets(a*34.0,pixel*34.0),
                        foamPockets(b*34.0,pixel*34.0),faceWeight);
                    if (pixel < .0045) {
                        vec2 beads = mix(foamPockets(sheetUV*92.0,pixel*92.0),
                            foamPockets(lipUV*92.0,pixel*92.0),faceWeight);
                        pockets += beads*(1.0-smoothstep(.001,.0045,pixel));
                    }
                    pockets *= 1.0-smoothstep(.003,.011,pixel);
                    foam *= 1.0-.66*min(1.0,pockets.x);
                    shade += .69*pockets.y;
                }
            }
            vec3 foamColor = mix(vec3(.42,.57,.56),vec3(.92,.99,.98),foam)*shade*frothLight;
            foamColor *= mix(1.0,.42+.58*max(0.0,dot(surface,frame.toLight.xyz)),faceWeight);
            composite = mix(composite,foamColor,min(.97,foam));
        }
    }
    if(localWater && !startsWet){
        float t=frame.waterOptics.z;
        float waterDepth=max(.0,head-seabed(p).x);
        // Depth of the visible terrain, projected along the camera ray. The
        // original bed grid is deliberately coarser than bank geometry.
        float column=max(.0,(limit-crossAt)*max(.14,abs(ray.y)));
        if(depth>.999999) column=max(2.,waterDepth);
        float fog=1.-exp(-(.00026+.00018*smoothstep(5.,17.,length(frame.waterFloor[1].xy)))*crossAt);
        float white=riverAir(p);
        float footprint=crossAt/(float(textureSize(sceneColor,0).y)*max(.08,abs(ray.y)));
        {
            // River foam is the simulated air fraction, carried by the simulated
            // current. Sea foam is laid down where crests break and decays in
            // place. Texture only decides where a given density tears open.
            vec3 river=composite;
            float steep=length(surface.xz)/max(.2,surface.y);
            // Wind-sea whitecaps: crests steeper than about 1/7 of a wavelength
            // (slope near .45) spill.
            float whitecap=smoothstep(.38,.62,steep)*smoothstep(.4,.9,datum.y)
                *smoothstep(4.,11.,length(frame.waterFloor[1].xy))*(folded?0.:1.);
            float aer=clamp(mix(max(seaFoam,whitecap),white,channel),0.,1.);
            float density=pow(smoothstep(.06,.95,aer),1.4);
            if(density>.002){
                // Advect with the current averaged over about a metre. The
                // shear beside a rock would otherwise tear the texture into
                // filaments long before a phase reset.
                vec2 mean=.2*(flow+riverFlow(p+vec2(1.1,0))+riverFlow(p-vec2(1.1,0))
                             +riverFlow(p+vec2(0,1.1))+riverFlow(p-vec2(0,1.1)));
                vec2 fa,fb;float wb;
                carriedCoords(p,mean,t,fa,fb,wb);
                float fp=footprint*.9;
                float ta,tb;
                float film=mix(foamFilm(fa*2.3,density,fp*2.6,ta),foamFilm(fb*2.3,density,fp*2.6,tb),wb);
                float thick=mix(ta,tb,wb);
                // A horizontal projection streaks down steep faces. Sample the
                // same film in the plane of the crest there instead.
                float wv=1.-smoothstep(.4,.85,abs(surface.y));
                if(wv>.01){
                    float tv;
                    vec2 crest=vec2(.894427,-.447214);
                    float fv=foamFilm(vec2(dot(p,crest),crossing.y)*.9+vec2(13.,7.),density,
                        .9*crossAt/float(textureSize(sceneColor,0).y),tv);
                    film=mix(film,fv,wv);
                    thick=mix(thick,tv,wv);
                }
                float cover=film;
                // Lambertian raft lit like the rocks; dense crowns stand proud
                // of the film and catch more sky.
                vec3 n=normalize(normal+vec3(0,.6*thick,0));
                float sunVis=surfaceSun(crossing,min(column,waterDepth),1.);
                vec3 lit=frame.radiance.rgb*max(0.,dot(n,frame.toLight.xyz))*mix(.3,1.,sunVis)
                        +waterIrradiance(n);
                vec3 foamColor=vec3(.80,.84,.85)*lit/pi;
                float thin=(.55+.45*thick)*(.6+.4*density);
                foamColor*=.78+.3*thick;
                river=mix(river,foamColor,cover*thin*(1.-smoothstep(120.,300.,crossAt)));
            }
            composite=river;
#ifdef WATER_DEBUG
            composite=vec3(aer,speed/5.,channel)*frame.radiance.rgb*.1;
#endif
        }
        composite=mix(composite,vec3(.34,.50,.63),fog);
    }
#ifdef SWELL_DEBUG
    if(regionalWater()){Breaker b=breakerAt(p);vec4 sw=swellField(p);float t=frame.waterOptics.z;return vec3(sw.w,swellGroup(sw.x+t/swellPeriod,p.x,p.y,t),b.h0*.5);}
#endif
    return startsWet ? oceanPath(composite,eye+ray*start,ray,crossAt-start,true,1.0) : mix(mix(composite,sprayLight,mist),distant,horizon);
}

#endif
