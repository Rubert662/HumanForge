#ifndef ENGINE_WEATHER_GLSL
#define ENGINE_WEATHER_GLSL
// Layers over 60 m thick, and any over open sea, are weather seen from far below.
bool tallWeather() {
    return frame.chartGrid.w > .5 || frame.atmosphere.w - frame.atmosphere.z > 60.0;
}

// Trace in weather-space metres. A tall marine layer needs a proportionate
// horizontal reach or even the nearest cloud vanishes at beach eye level.
float weatherScale() {
    return tallWeather() ? clamp((frame.atmosphere.w-frame.atmosphere.z)/13.0,1.0,frame.chartGrid.w > .5 ? 12.0 : 40.0) : 1.0;
}

layout(set = 0, binding = 13) uniform sampler3D densityNoise;

// Air between the observer and a distant cloud veils its contrast. Apply
// this after integration so a long grazing path cannot saturate the horizon.
float marineVisibility(float distanceInLayer) {
    return exp(-.0034*distanceInLayer)*(1.0-smoothstep(270.0,480.0,distanceInLayer));
}

float marineDensity(vec3 p, float h, float weather, float footprint) {
    // Shear the top and distort the sampling grid with a second, rotated
    // volume. This keeps the flat condensation base while breaking up the
    // straight axes of the periodic weather grid.
    p.x += 4.3*h*h;
    float morph = frame.cloudVolume.x > .0 ? .0 : frame.cloudClock.z;   // Heads grow and thin out as they travel.
    p.y += morph;
    vec3 offset = textureLod(densityNoise,p.zxy/vec3(53,61,45),0.0).rgb-.5;
    p += vec3(3.6,1.8,3.2)*offset;
    vec3 uvw = p/vec3(83,58,97);
    vec3 cloud = textureLod(densityNoise,uvw,0.0).rgb;
    float roof = clamp(.42+.64*(weather-.3)+.39*(cloud.g-.46),.22,1.0);
    float profile = smoothstep(.0,.13,h)*(1.0-smoothstep(.54*roof,roof,h));
    float threshold = mix(.86,.26,frame.atmosphere.y)+(.49-weather)*.42;
    float mass = cloud.g-threshold+.06;
    if (mass < -.12 || profile <= 0.0) return .0;
    // Fade frequencies independently when integrating long shadow or
    // reflection rays. Keep the same large-scale silhouette in both.
    float detail = 1.0-smoothstep(.55,3.2,footprint);
    mass += (.5-cloud.b)*.14;
    if (detail > .0) {
        vec3 turbulence = textureLod(densityNoise,uvw.yzx*3.71+offset*.062,0.0).rgb;
        mass += detail*(.21*(turbulence.g-.5)+.16*(turbulence.b-.5));
        if (footprint < .95) {
            float wisps = textureLod(densityNoise,uvw.zxy*9.57+.19*turbulence,0.0).b;
            mass += .105*(wisps-.5)*(1.0-smoothstep(.28,.95,footprint));
        }
    }
    return .63*profile*smoothstep(-.015,.205,mass);
}

// Share of the sun that gets through a noise layer to a point below it: broad soft patches that travel with the clouds.
float cloudShade(vec3 world) {
    float strength = frame.cloudClock.w;
    if (strength <= 0.0 || frame.atmosphere.x < 0.5 || frame.cloudVolume.x > 0.0) return 1.0;
    float scale = weatherScale();
    vec3 toSun = frame.toLight.xyz;
    float middle = mix(frame.atmosphere.z, frame.atmosphere.w, .28);
    vec3 p = (world + toSun*max((middle-world.y)/max(toSun.y,.10),.0)+vec3(frame.cloudClock.x,0,frame.cloudClock.y))/scale;
    float weather = textureLod(densityNoise,vec3(p.x/370.0+.31,.31,p.z/420.0+.52),0.0).g;
    p.x += 4.3*.078; p.y += frame.cloudClock.z;
    p += vec3(3.6,1.8,3.2)*(textureLod(densityNoise,p.zxy/vec3(53,61,45),0.0).rgb-.5);
    float mass = textureLod(densityNoise,p/vec3(83,58,97),0.0).g-mix(.86,.26,frame.atmosphere.y)-(.49-weather)*.42+.06;
    return 1.0-strength*smoothstep(-.03,.13,mass);
}

float cloudDensity(vec3 position, float low, float high, float footprint) {
    float height = clamp((position.y - low) / (high - low), 0.0, 1.0);
    if (height <= 0.0 || height >= 1.0)
        return 0.0;
    vec2 weatherCoord = position.xz / vec2(370.0, 420.0) + vec2(0.31, 0.52);
    float weather = textureLod(densityNoise, vec3(weatherCoord.x, 0.31, weatherCoord.y), 0.0).g;
    if (tallWeather())
        return marineDensity(position,height,weather,footprint);
    float envelope = smoothstep(0.0, 0.16, height)
        * (1.0 - smoothstep(mix(0.32, 0.78, weather), 1.0, height));
    vec3 coord = position / vec3(94.0, 49.0, 112.0);
    vec3 channels = textureLod(densityNoise, coord, 0.0).rgb;
    float detail = 1.0 - smoothstep(1.5, 4.5, footprint);
    float field = mix(channels.g, channels.r, detail);
    float threshold = mix(0.83, 0.27, frame.atmosphere.y) + (0.53 - weather) * 0.60;
    if (field <= threshold)
        return 0.0;
    float erosion = mix(0.035, channels.b * 0.095, detail);
    if (detail > 0.0 && field < threshold + 0.26) {
        float fine = textureLod(densityNoise, coord * 1.63 + vec3(0.13, 0.29, 0.43), 0.0).b;
        erosion += detail * fine * 0.075;
    }
    return smoothstep(threshold, threshold + 0.15, field - erosion) * envelope;
}

#endif
