#ifndef ENGINE_WATER_FIELD_GLSL
#define ENGINE_WATER_FIELD_GLSL

// The analytic water surface: charted stages, the live tile, regional waves
// and coastal breakers. Shared by the water field pass (post/water_field.comp),
// which caches it around the camera each frame, and by post/water.glsl.

#include "common/ocean.glsl"
#include "common/weather.glsl"

const ivec2 waterGrid = ivec2(32, 16);

// Regional water, with a chart of currents and stages, has a pipeline of its own (PostPipeline::prepare): drivers take
// minutes over both kinds in one program, and make a slower one. Surf stays a question for every frame; as a constant
// it makes the surface march slower on NVIDIA.
#ifdef ENGINE_WATER_FIELD_PASS
const bool waterRegional = true;
#else
layout(constant_id = 1) const bool waterRegional = false;
#endif

float waveCell(ivec2 cell) {
    cell = clamp(cell, ivec2(0), waterGrid - 1);
    int index = cell.y * waterGrid.x + cell.x;
    return frame.waterHeights[index / 4][index % 4];
}

layout(std430, set = 0, binding = 22) readonly buffer WaterChart {
    vec2 points[];
} chart;

// Same piecewise planar interpolation as Surface::seabed and the floor mesh.
vec2 seabed(vec2 p) {
    int side = max(2,int(frame.chartGrid.w));
    vec2 cell = clamp((p-frame.chartGrid.xy) * frame.chartGrid.z, vec2(0), vec2(side-1));
    ivec2 ij = min(ivec2(cell), ivec2(side-2));
    vec2 f = cell - vec2(ij);
    int k = ij.y * side + ij.x;
    return (1.0-max(f.x,f.y))*chart.points[k] + abs(f.x-f.y)*chart.points[k+(f.x>=f.y ? 1 : side)]
        + min(f.x,f.y)*chart.points[k+side+1];
}

// Regional charts append two immutable layers to the bottom soundings.
bool regionalWater(){return waterRegional;}
vec2 waterLayer(vec2 p,int layer){
    int side=int(frame.chartGrid.w);
    vec2 cell=clamp((p-frame.chartGrid.xy)*frame.chartGrid.z,vec2(0),vec2(side-1));
    ivec2 ij=min(ivec2(cell),ivec2(side-2));
    vec2 f=cell-vec2(ij);
    int k=ij.y*side+ij.x+side*side*layer;
    return mix(mix(chart.points[k],chart.points[k+1],f.x),
               mix(chart.points[k+side],chart.points[k+side+1],f.x),f.y);
}
float stillLevel(vec2 p){
    return frame.waterMaximum.y+(regionalWater()?waterLayer(p,2).x:0.);
}
int reachChannels(){return max(2,int(frame.waterFloor[3].z+.5));}
vec2 detailReach(vec2 p,int ch,vec2 coarse);
// Oil film thickness (m) and water depth from the live liquid tile.
vec2 liquidFilm(vec2 p){return reachChannels()>=5?detailReach(p,4,vec2(0)):vec2(0);}
vec2 detailReach(vec2 p,int ch,vec2 coarse){
    vec4 box=frame.waterFloor[2];
    if(box.z<2.) return coarse;
    vec2 q=(p-box.xy)/frame.waterFloor[3].x;
    vec2 edges=min(q,box.zw-1.-q);
    float margin=min(edges.x,edges.y);
    if(margin<=0.)return coarse;
    int w=int(box.z),n=int(frame.chartGrid.w),c=reachChannels();
    vec2 local;
    if(ch==1&&margin>1.){
        // The level is drawn with a quadratic B-spline: its slope is
        // continuous, so sun glints follow the flow instead of lighting up
        // whole cells as flat facets.
        vec2 g=q-.5,base=floor(g),f=g-base;
        vec2 w0=.5*(1.-f)*(1.-f),w2=.5*f*f,w1=1.-w0-w2;
        int k0=3*n*n+c*(int(base.y)*w+int(base.x))+ch;
        local=vec2(0);
        for(int y=0;y<3;++y){
            float wy=y==0?w0.y:(y==1?w1.y:w2.y);
            int row=k0+c*w*y;
            local+=wy*(w0.x*chart.points[row]+w1.x*chart.points[row+c]+w2.x*chart.points[row+2*c]);
        }
    }else{
        int k=3*n*n+c*(int(q.y)*w+int(q.x))+ch;
        vec2 f=fract(q);
        local=mix(mix(chart.points[k],chart.points[k+c],f.x),
            mix(chart.points[k+c*w],chart.points[k+c*w+c],f.x),f.y);
    }
    return mix(coarse,local,min(1.,.05*margin));
}
// Outside the live tile the charted currents carry on, so the river does
// not stop at the simulated area's edge.
vec2 riverFlow(vec2 p){
    if(frame.waterFloor[3].y>.5)return detailReach(p,0,waterLayer(p,1));
    return detailReach(p,0,waterLayer(p,1))*(.84+.32*regionalFront(p.x,p.y,frame.waterOptics.z));
}
// Coastal swell field appended after the reach (Surface::buildSwell).
int swellSide(){return (int(frame.chartGrid.w)-1)/swellStride+1;}
int swellBase(){
    vec4 box=frame.waterFloor[2];
    int n=int(frame.chartGrid.w);
    return 3*n*n+(box.z>=2.?reachChannels()*int(box.z)*int(box.w):0);
}
// Phase (cycles), its gradient and sheltering on a cubic B-spline, so the
// crest lines and wavelength stay smooth across the 32 m samples.
vec4 swellField(vec2 p){
    int m=swellSide(),base=swellBase();
    float spacing=float(swellStride)/frame.chartGrid.z;
    vec2 q=(p-frame.chartGrid.xy)/spacing;
    vec2 c=floor(q),t=q-c,u=1.-t;
    vec4 wx=vec4(u.x*u.x*u.x,3.*t.x*t.x*t.x-6.*t.x*t.x+4.,-3.*t.x*t.x*t.x+3.*t.x*t.x+3.*t.x+1.,t.x*t.x*t.x)/6.;
    vec4 wz=vec4(u.y*u.y*u.y,3.*t.y*t.y*t.y-6.*t.y*t.y+4.,-3.*t.y*t.y*t.y+3.*t.y*t.y+3.*t.y+1.,t.y*t.y*t.y)/6.;
    vec4 dx=vec4(-.5*u.x*u.x,.5*(3.*t.x*t.x-4.*t.x),.5*(-3.*t.x*t.x+2.*t.x+1.),.5*t.x*t.x);
    vec4 dz=vec4(-.5*u.y*u.y,.5*(3.*t.y*t.y-4.*t.y),.5*(-3.*t.y*t.y+2.*t.y+1.),.5*t.y*t.y);
    vec4 o=vec4(0);
    for(int j=0;j<4;++j){
        int z=clamp(int(c.y)-1+j,0,m-1);
        for(int i=0;i<4;++i){
            int x=clamp(int(c.x)-1+i,0,m-1);
            vec2 v=chart.points[base+z*m+x];
            o+=vec4(wx[i]*wz[j]*v.x,dx[i]*wz[j]*v.x,wx[i]*dz[j]*v.x,wx[i]*wz[j]*v.y);
        }
    }
    o.yz/=spacing;
    return o;
}
// Wind-sea fetch factor and bed slope.
vec2 swellCoast(vec2 p){
    int m=swellSide(),base=swellBase()+m*m;
    vec2 q=clamp((p-frame.chartGrid.xy)*frame.chartGrid.z/float(swellStride),vec2(0),vec2(m-1));
    ivec2 ij=min(ivec2(q),ivec2(m-2));
    vec2 f=q-vec2(ij);
    int k=base+ij.y*m+ij.x;
    return mix(mix(chart.points[k],chart.points[k+1],f.x),mix(chart.points[k+m],chart.points[k+m+1],f.x),f.y);
}
float sq(float x){return x*x;}
struct Breaker{float elevation,h0,depth,d,curl,relief,q,wavelength;};
// Same as Surface::breaker.
Breaker breakerCore(vec2 p,vec2 h,float sea,float raw,vec2 coast){
    Breaker b=Breaker(0.,0.,0.,0.,0.,0.,0.,1.);
    b.depth=max(raw,0.)+.25;
    vec4 s=swellField(p);
    float t=frame.waterOptics.z;
    vec2 w=frame.waterFloor[1].xy;
    b.h0=sea*swellRamp(-.6,.25,raw)*swellDeepHeight(frame.waterOptics.y,s.w,w.x,w.y,s.x+t/swellPeriod,p.x,p.y,t);
    b.elevation=swellElevation(s.x,b.h0,b.depth,t);
    b.wavelength=1./max(1e-4,length(s.yz));
    b.d=-swellPhase(s.x,t)*b.wavelength;
    b.curl=swellCurl(b.h0,b.depth,coast.y);
    b.relief=swellRelief(b.elevation,b.h0,b.depth);
    b.q=b.h0>0.?swellRatio(b.h0,b.depth):0.;
    return b;
}
Breaker breakerAt(vec2 p){
    vec2 h=waterLayer(p,2);
    float sea=swellRamp(.18,.3,h.y);
    if(sea<=0.)return Breaker(0.,0.,0.,0.,0.,0.,0.,1.);
    float raw=frame.waterMaximum.y+h.x-seabed(p).x;
    if(raw<=-.6)return Breaker(0.,0.,0.,0.,0.,0.,0.,1.);
    return breakerCore(p,h,sea,raw,swellCoast(p));
}
// Same as breakerAt, from lookups the caller already made.
Breaker breakerFrom(vec2 p,vec2 h,float bed,vec2 coast){
    float sea=swellRamp(.18,.3,h.y);
    if(sea<=0.)return Breaker(0.,0.,0.,0.,0.,0.,0.,1.);
    float raw=frame.waterMaximum.y+h.x-bed;
    if(raw<=-.6)return Breaker(0.,0.,0.,0.,0.,0.,0.,1.);
    return breakerCore(p,h,sea,raw,coast);
}
// The breaker of the last waterHeight call, for callers that need both at
// the same point (the march and signedSurface).
Breaker lastBreaker=Breaker(0.,0.,0.,0.,0.,0.,0.,1.);
vec2 lastBreakerAt=vec2(1e30);
// Whitewater fraction from the live simulation, and beyond it an estimate
// from the charted current: rapids above about 1.5 m/s entrain air.
float riverAir(vec2 p){
    vec2 coarse=waterLayer(p,1);
    float rough=smoothstep(1.3,3.4,length(coarse))*(1.-smoothstep(.08,.2,waterLayer(p,2).y));
    return clamp(detailReach(p,1,vec2(0.,.6*rough)).y,0.,1.);
}
bool beachBreak() { return frame.chartGrid.w > .5 && frame.waterFloor[0].z > .5; }

float waterHeightAnalytic(vec2 xz) {
    vec2 cell = clamp((xz - frame.waterMinimum.xz) / (frame.waterMaximum.xz - frame.waterMinimum.xz),
        vec2(0), vec2(1)) * vec2(waterGrid - 1);
    ivec2 first = ivec2(cell);
    vec2 t = fract(cell);
    float level = frame.waterMaximum.y;
    if (!regionalWater() && frame.waterOptics.y > 0.0) {
        level += frame.waterOptics.y * oceanSwell(xz.x,xz.y,frame.waterOptics.z);
    }
    if (frame.waterOptics.w > 0.0) {
        float offset = distance(xz, frame.waterSplash.xz) - 3.8 * frame.waterSplash.w;
        if (abs(offset) < 3.0)
            level += frame.waterOptics.w * exp(-offset * offset * 1.6) * cos(offset * 5.0);
    }
    level += mix(
        mix(waveCell(first), waveCell(first + ivec2(1, 0)), t.x),
        mix(waveCell(first + ivec2(0, 1)), waveCell(first + ivec2(1)), t.x), t.y);
    for (int i=0; i<4; ++i) {
        vec3 shape = frame.trailShapes[i].xyz;
        if (shape.z <= 0.0) break;
        vec4 axis = frame.trailAxes[i];
        vec2 delta = xz-axis.xy;
        float aft = -dot(delta,axis.zw);
        if (aft <= 0.0 || aft >= shape.y) continue;
        float d = abs(dot(delta,vec2(-axis.w,axis.z))) - (.35*shape.x+.34*aft);
        float spread = .62+.046*aft;
        if (abs(d) > 3.0*spread) continue;
        float envelope = min(1.0,aft/shape.x)*(1.0-aft/shape.y);
        level += .13*min(1.0,shape.z)*envelope*cos(3.4*d)*exp(-d*d/(spread*spread));
    }
    if(regionalWater()){
        vec2 h=waterLayer(xz,2);
        vec2 c=riverFlow(xz), w=frame.waterFloor[1].xy;
        float bed=seabed(xz).x;
        float depth=frame.waterMaximum.y+h.x-bed;
        vec2 coast=swellCoast(xz);
        lastBreaker=breakerFrom(xz,h,bed,coast);
        lastBreakerAt=xz;
        level+=(frame.waterFloor[3].y>.5?detailReach(xz,1,vec2(h.x,0)).x:h.x+detailReach(xz,1,vec2(0)).x)+regionalWave(xz.x,xz.y,frame.waterOptics.z,w.x,w.y,c.x,c.y,h.y,depth,
            frame.waterOptics.y,coast.x)+lastBreaker.elevation;
    } else if (frame.chartGrid.w > .5) {
        float depth = frame.waterMaximum.y - seabed(xz).x;
        if (depth < 3.5 || abs(level-frame.waterMaximum.y) > .42*depth) {
            float phase = shorePhase(xz.x,xz.y,frame.waterOptics.z,depth);
            level = frame.waterMaximum.y + shoalDisplacement(level-frame.waterMaximum.y,frame.waterOptics.y,phase,depth);
        }
        if (beachBreak()) {
            float sea = frame.waterMaximum.y;
            level = sea+coastLevel(level-sea,xz.x,xz.y-frame.waterFloor[0].x,
                frame.waterOptics.z,depth,frame.waterFloor[0].y);
        }
    }
    return level;
}


// Cached water field (post/water_field.comp): nested square levels of
// fieldSize^2 texels centred on the camera, the finest 6.25 cm wide. Each
// level holds the height; the inner fieldBreakerLevels also hold the breaker
// phase (cycles), wavelength, curl and relief that shape the lip.
const int fieldLevels = 9;
const int fieldBreakerLevels = 4;
const int fieldSize = 512;
float fieldTexel(int level) { return .0625 * exp2(float(level)); }
// Lower corner of a level. Snapped to two texels so texel centres stay put
// in the world as the camera moves.
vec2 fieldOrigin(int level) {
    float texel = fieldTexel(level);
    return floor(frame.cameraPosition.xz / (2.0 * texel)) * (2.0 * texel) - .5 * float(fieldSize) * texel;
}

#endif
