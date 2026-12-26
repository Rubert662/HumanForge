// Shared scalar wave model. Included from surface.cpp and water.glsl so
// buoyancy, the render intersection and the breaker mask use one phase.
float oceanSwell(float x, float z, float t) {
    // Directional components obey omega = sqrt(g * length(k)). Frequencies
    // are precomputed in radians/second. The offset phases avoid a flat start.
    float h = .26f*sin(.178f*x + .206f*z - 1.634f*t + .62f)
            + .22f*sin(.053f*x + .374f*z - 1.925f*t + 2.28f)
            + .18f*sin(-.242f*x + .434f*z - 2.208f*t + 5.04f)
            + .16f*sin(.467f*x + .343f*z - 2.384f*t + 3.35f)
            + .14f*sin(.238f*x + .812f*z - 2.881f*t + 1.47f)
            + .10f*sin(-.672f*x + .843f*z - 3.252f*t + 4.81f)
            + .08f*sin(.937f*x + 1.085f*z - 3.751f*t + .34f)
            + .06f*sin(-.336f*x + 1.925f*z - 4.378f*t + 2.96f);
    // Sharpen crests and broaden troughs with a zero-mean second order term.
    // Long group envelopes travel more slowly than the individual crests.
    float group = .79f + .21f*sin(.046f*x + .087f*z - .31f*t)
                      + .13f*sin(-.071f*x + .033f*z - .23f*t);
    return group*(h + .15f*(h*h - .106f)) / 1.26f;
}

float shorePhase(float x, float z, float t, float depth) {
    // Incoming fronts bend along the shelf. A smaller crossing swell
    // staggers the break along each contour rather than lifting it as a ring.
    return depth*2.65f + t*2.25f - .27f*z + .18f*x
        + .77f*sin(.4f*x + .13f*z - .71f*t);
}

float shoalDisplacement(float offset, float swell, float phase, float depth) {
    if (depth <= 0.0f) return 0.0f;
    float breaking = max(0.0f,1.0f-abs(depth-1.5f)*.5f);
    float s = sin(phase);
    float front = s + .23f*(s*s-.5f);
    float displacement = offset*(1.0f-.74f*breaking) + .83f*swell*breaking*front;
    // Depth-limited dissipation. Keep a positive water column over the sand.
    float limit = .42f*depth;
    return clamp(depth*.87f,0.0f,1.0f)*clamp(displacement,-limit,limit);
}

// Positive Z is shoreward. Coordinates are relative to the authored beach.
// Keep the same equations for CPU immersion, swimmer drift and optical rays.
float coastFade(float x) {
    x = clamp(x,0.0f,1.0f);
    return x*x*(3.0f-2.0f*x);
}

float crestOffset(float x, float z, float t) {
    float s = z + 26.0f - 5.2f*t + 2.35f*sin(.091f*x+.25f*t)
        + .72f*sin(.26f*x-.46f*t) + .14f*sin(.79f*x+.81f*t);
    return s - 34.0f*floor(s/34.0f+.5f);
}

float rollerRadius(float x, float front, float t) {
    float strength = coastFade((front+38.0f)/19.0f)*coastFade((-front-2.0f)/14.0f);
    return strength*(1.28f+.25f*sin(.11f*x-.36f*t)+.12f*sin(.43f*x+.61f*t));
}

float boreHeight(float x, float z, float age) {
    if (age < 0.0f || age >= 30.0f) return 0.0f;
    // A long asymmetric pulse with a leading drawdown and a slower recession.
    float d = z+109.0f-9.6f*age+2.1f*sin(.064f*x)+.46f*sin(.312f*x);
    float pulse = coastFade(age*.4f)*coastFade((30.0f-age)*.2f);
    float h = d/max(5.0f,9.0f-.08f*z);
    float tail = d/31.0f;
    float leader = (d-18.0f)/8.0f;
    float profile = d>0.0f ? 1.0f/(1.0f+h*h*h*h) : 1.0f/(1.0f+tail*tail);
    return pulse*(8.8f*profile-1.18f/(1.0f+leader*leader))
        *coastFade((z+155.0f)/34.0f)*coastFade((40.0f-z)/42.0f);
}

// Seconds from the local lip strike. Break at different depths along the
// front so the plunge peels laterally instead of closing as one wall.
float plungeAge(float x, float front) {
    float strike = -13.55f + 1.65f*sin(.193f*x+.36f) + .43f*sin(.68f*x+1.4f)
        + .16f*sin(1.63f*x);
    return (front-strike)/5.2f;
}

// The splash runs slightly faster than the incoming roller. Its leading
// edge throws up a secondary ridge with a broader turbulent wake behind.
float plungeFoot(float x, float age) {
    return 1.94f+.87f*age+.17f*sin(1.57f*x-3.1f*age)+.08f*sin(3.5f*x+4.8f*age);
}

float plungeEnergy(float age) {
    return coastFade((age+.075f)*4.6f)*coastFade((2.48f-age)*.51f);
}

float coastLevel(float level, float x, float z, float t, float depth, float age) {
    if (z > -68.0f && z < 32.0f) {
        float d = crestOffset(x,z,t);
        float r = rollerRadius(x,z-d,t);
        // The long back and steep face merge into a turbulent bore in the shallows.
        float a = d < 0.0f ? d*.146f : d/(.65f+.36f*r);
        float crest = 2.12f*r/(1.0f+a*a)*coastFade((17.0f-abs(d))*.14f);
        if (z-d > -16.5f && z-d < 2.0f && d > -9.0f && d < 8.0f) {
            float impact = plungeAge(x,z-d);
            float energy = plungeEnergy(impact);
            crest *= 1.0f-.64f*coastFade((impact+.02f)*1.83f)*coastFade((d+9.0f)*.17f);
            if (energy > .0f) {
                float s = d-plungeFoot(x,impact);
                float spread = 1.0f/(1.0f+s*s*(s>0.0f ? 2.9f : .62f));
                float chop = .15f*sin(4.1f*x+5.6f*s-5.2f*t)+.085f*sin(8.4f*x-8.1f*s+3.5f*t)
                    +.055f*sin(14.2f*x+10.1f*s-7.5f*t);
                float run = coastFade((8.0f-d)*.5f)*coastFade((d+9.0f)*.25f);
                float splash = .83f*coastFade((.92f-impact)*1.45f)+.40f;
                crest += energy*run*coastFade((depth+.27f)*1.5f)
                    *(spread*(splash+chop)+.26f/(1.0f+2.1f*(s-1.48f)*(s-1.48f)));
            }
        }
        float wash = coastFade((z+21.0f)*.08f)*coastFade((2.3f-depth)*.6f)
            *coastFade((depth+.84f)*1.3f);
        // The run-up accelerates with the leading bore and takes longer
        // to drain. Use a whole turn per passing crest at the wrap.
        float theta = 1.48f-.18479957f*d+.34f*sin(.33f*x-.61f*t);
        float swash = .23f+.46f*sin(theta+.32f*sin(theta))
            +.063f*sin(.86f*x+.72f*t)+.035f*sin(3.7f*x+.69f*z-1.8f*t);
        level += crest + wash*swash;
    }
    return level + boreHeight(x,z,age);
}

// Polynomial smooth union in metres. Blend gradients at the junction
// without altering the field farther than width from the intersection.
float waveUnion(float a, float b, float width) {
    float h = max(width-abs(a-b),0.0f)/width;
    return min(a,b)-.25f*width*h*h;
}

float lipDrop(float x, float front, float t) {
    float fall = clamp(1.0f+plungeAge(x,front)*1.38f,.0f,1.14f);
    return .76f-.46f*coastFade((front+23.0f)*.13f)-1.38f*fall*fall + .10f*sin(1.23f*x-2.8f*t)
        + .065f*sin(2.7f*x-4.1f*t) + .026f*sin(7.62f*x+3.7f*t);
}

// Signed union of the height field with an overturning shell. Cutting the
// interior after the union lets a ray enter, leave and re-enter the water.
float rollerField(float field, float x, float y, float z, float t, float age) {
    if (z < -43.0f || z > 4.0f) return field;
    y -= boreHeight(x,z,age);
    if (y > 4.5f || y < -.6f) return field;
    float d = crestOffset(x,z,t);
    if (abs(d)>4.0f) return field;
    float r = rollerRadius(x,z-d,t);
    if (r < .12f || abs(d)>2.2f*r) return field;
    float collapse = coastFade((plungeAge(x,z-d)+.03f)*2.24f);
    if (collapse >= 1.0f) return field;
    float v = y-(1.02f-.39f*collapse)*r;
    float u = d-.56f*r-.17f*v;
    float radial = sqrt(u*u+v*v);
    float edge = lipDrop(x,z-d,t)*r-v;
    float ragged = .035f*sin(4.32f*x+2.63f*y-3.45f*t)
        + .018f*sin(8.72f*x-6.4f*y+4.8f*t);
    float shell = -waveUnion(1.16f*r-radial+r*ragged,-edge,.22f*r);
    float joined = waveUnion(field,shell,.38f*r);
    float hollow = radial-(.86f+.4f*ragged)*r*(1.0f-collapse);
    float result = -waveUnion(-joined,hollow,.23f*r);
    return field+(1.0f-collapse)*coastFade((r-.12f)*3.0f)*(result-field);
}

// The same wind sea and channel displacement run on CPU and GPU.
// Weight fixed directions instead of rotating phase at kilometre distances.
float regionalFront(float x,float z,float t) {
    float band=.51f+.32f*sin(.0011f*x+.00074f*z-.044f*t)
        +.22f*sin(.00133f*z-.00052f*x-.026f*t+.85f);
    return clamp(band,0.f,1.f);
}
// Foam rides on material coordinates advected by the flow. Two layers are
// regenerated half a cycle apart, each while its weight is zero; the cycle
// phase varies smoothly in space so no frame regenerates everywhere at once.
const float foamCycle=6.f;
float foamOffset(float x,float z){
    return .5f+.33f*sin(.071f*x+.043f*z)*sin(.052f*z-.088f*x)+.14f*sin(.19f*x-.23f*z);
}
float foamAge(float offset,float t,int layer){
    float c=t/foamCycle+offset+.5f*float(layer);
    return c-floor(c);
}
// Water bodies of a regional chart, shared by physics and shading:
// 0 open sea (swell, surf and wind sea), 1 river (live shallow-water
// simulation and current-driven foam), 2 lake (still, fetch-limited chop).
const int waterSea=0;
const int waterRiver=1;
const int waterLake=2;
int waterKind(float exposure,float speed){
    if(exposure>.18f)return waterSea;
    return speed>.08f || exposure<.078f ? waterRiver : waterLake;
}
// Coastal swell. A precomputed phase field (Surface::swell, in cycles) holds
// the first-arrival time of a long-period swell entering from the open sea,
// solved over the bathymetry, so crests refract onto every coast and always
// travel shoreward. Heights follow linear shoaling until the depth limit.
const int swellStride=6;
const float swellPeriod=8.f;
const float swellOmega=.78539816f;
const float swellGamma=.78f;
float swellRamp(float a,float b,float x){return coastFade((x-a)/(b-a));}
// Wavenumber (rad/m) from the linear dispersion relation (Eckart).
float swellNumber(float depth){
    float h=max(depth,.05f);
    float x=swellOmega*swellOmega*h/9.81f;
    return x/(h*sqrt(tanh(x)));
}
// Shoaling coefficient sqrt(cg0/cg).
float swellShoaling(float depth){
    float k=swellNumber(depth),kh=min(k*max(depth,.05f),8.f);
    float n=.5f+kh/sinh(2.f*kh);
    return sqrt((9.81f/(2.f*swellOmega))/(n*swellOmega/k));
}
// Sets of larger waves arrive with the crests; heights also vary along a
// crest, so it breaks in sections that spread sideways as it shoals.
float swellGroup(float cycles,float x,float z,float t){
    float set=sin(6.2831853f*cycles/7.3f+.8f*sin(.0093f*x-.0061f*z));
    float along=sin(.019f*x+.014f*z+.043f*t)*sin(.041f*x-.029f*z-.061f*t)
        +.45f*sin(.083f*x-.067f*z+.11f*t);
    return (.8f+.22f*set)*(.86f+.18f*along);
}
// Deep-water height of the swell reaching this point. cycles is the running
// phase, so sets stay attached to their crests.
float swellDeepHeight(float amplitude,float shelter,float wx,float wz,float cycles,float x,float z,float t){
    float speed=sqrt(wx*wx+wz*wz);
    return 1.1f*amplitude*shelter*(.45f+.55f*min(1.f,speed/16.f))*swellGroup(cycles,x,z,t);
}
// Unbroken height over breaking height. Above one the wave has broken.
float swellRatio(float h0,float depth){
    return h0*swellShoaling(depth)/(swellGamma*max(depth,.02f));
}
// Wave height after breaking: shoaled height, saturated at gamma*depth.
float swellHeightAt(float h0,float depth){
    float q=swellRatio(h0,depth);
    return swellGamma*max(depth,0.f)*q/pow(1.f+pow(q,6.f),1.f/6.f);
}
float besselI0(float x){
    float y=x*x*.25f;
    return 1.f+y*(1.f+y*(.25f+y*(.027777778f+y*.0017361111f)));
}
// Profile for phase f in [-.5,.5), crest at zero and the shoreward face at
// negative f. Unbroken waves sharpen and lean forward as they shoal; broken
// waves become bores with a steep front and a long linear back.
float swellShape(float f,float q){
    float s=swellRamp(.15f,1.f,q),b=swellRamp(.92f,1.3f,q);
    float th=6.2831853f*f;
    float ta=th-.62f*s*(1.f-cos(th));
    float kap=.3f+3.f*s*s;
    float wave=(exp(kap*(cos(ta)-1.f))-exp(-kap)*besselI0(kap))/(1.f-exp(-2.f*kap));
    float w=.08f;
    float v=f< -w ? f+1.f : f;
    float bore=v<0.f ? coastFade(1.f+v/w) : 1.f-v/(1.f-w);
    bore=bore*bore*(1.6f-.6f*bore)-.42f;
    return wave+(bore-wave)*b;
}
float swellPhase(float cycles,float t){
    float f=cycles+t/swellPeriod;
    return f-floor(f+.5f);
}
// Elevation of the coastal swell. cycles: phase field; h0: deep-water height.
float swellElevation(float cycles,float h0,float depth,float t){
    if(h0<=0.f || depth<=0.f)return 0.f;
    return swellHeightAt(h0,depth)*swellShape(swellPhase(cycles,t),swellRatio(h0,depth));
}
// Curl radius of a plunging lip. Plunging needs a steep bed relative to the
// wave steepness (Iribarren number); flat beaches spill instead. The lip
// exists only briefly after the break, while the ratio climbs past one.
float swellCurl(float h0,float depth,float slope){
    if(h0<=0.f || depth<=.1f)return 0.f;
    float q=swellRatio(h0,depth);
    float life=swellRamp(.86f,1.f,q)*(1.f-swellRamp(1.1f,1.38f,q));
    float H=swellHeightAt(h0,depth);
    float xi=slope/sqrt(max(H,.01f)/(1.56f*swellPeriod*swellPeriod));
    return .5f*H*life*swellRamp(.18f,.6f,xi);
}
// Height of the water under the lip relative to the trough, used to place
// the curl on the crest.
float swellRelief(float elevation,float h0,float depth){
    return elevation+.45f*swellHeightAt(h0,depth);
}
float breakerShell(float field,float d,float r,float relief,float x,float z,float t){
    if(r<.24f || abs(d)>4.7f || relief<-.7f || relief>4.9f)return field;
    float a=relief-1.02f*r;
    float b=d-1.04f*r-.09f*a;
    float radial=sqrt(a*a+b*b);
    float drop=.15f+.39f*sin(.082f*x-.054f*z+.88f*t);
    // Lip irregularity from incommensurate, slowly drifting modes. A single
    // short mode reads as a regular row of teeth along the whole crest.
    float ragged=.026f*sin(1.73f*x+.61f*z-.7f*t)*sin(4.37f*x-1.19f*z+1.3f*t)
        +.011f*sin(9.13f*x+5.31f*z-3.1f*t);
    float outer=max(radial-r*(1.18f+ragged),-a-r*drop);
    float liquid=waveUnion(field,outer,.21f*r);
    float inner=radial-r*(.88f+ragged);
    float shaped=-waveUnion(-liquid,inner,.09f*r);
    return field+(shaped-field)*coastFade((r-.24f)*2.4f);
}
float regionalWave(float x,float z,float t,float wx,float wz,float u,float v,
                   float exposure,float depth,float amplitude,float fetch) {
    float front=regionalFront(x,z,t);
    float speed=sqrt(wx*wx+wz*wz);
    float inv=1.f/max(.1f,speed);
    float dx=wx*inv,dz=wz*inv;
    float strength=clamp(speed*.096f*(.58f+.73f*front),0.f,1.18f);
    float a=.069f*x+.097f*z,b=-.113f*x+.074f*z;
    float ha=sin(a-1.081f*t+.62f)+.18f*sin(2.f*a-2.162f*t-.33f);
    float hb=sin(b-1.151f*t+1.8f);
    float da=dx*.58f+dz*.814f,db=-dx*.837f+dz*.547f;
    float longSea=.52f*(max(0.f,da)*ha+max(0.f,-da)*sin(a+1.081f*t))
                 +.39f*(max(0.f,db)*hb+max(0.f,-db)*sin(b+1.151f*t));
    float group=.79f+.21f*sin(.025f*x+.039f*z-.217f*t);
    float wave=amplitude*strength*exposure*fetch*(longSea*group+.65f*oceanSwell(x,z,t));
    float fast=clamp((sqrt(u*u+v*v)-.1f)*.43f,0.f,1.f);
    float ripples=.55f*sin(.72f*x+1.41f*z-3.95f*t)+.45f*sin(-1.23f*x+.8f*z-3.78f*t);
    float boil=sin(.97f*x+.58f*z+1.7f*ripples)*sin(.51f*z-.45f*x-2.49f*t);
    float wet=clamp(depth*.87f,0.f,1.f);
    float run=(.018f+.051f*fast)*ripples+.102f*fast*boil;
    // River wave packets. Weight the opposing travelling waves by
    // the local current, keeping time outside the spatial velocity field
    // so neighbouring points cannot diverge in phase over long sessions.
    if(exposure<.078f){
        float river=clamp((.078f-exposure)/.046f,0.f,1.f);
        float rate=max(.25f,sqrt(u*u+v*v));
        float warp=sin(.33f*x-.42f*z+.77f*t)+.73f*sin(.65f*x+.19f*z-.51f*t);
        float px=1.83f*x+.56f*z+1.42f*warp;
        float pz=1.72f*z-.38f*x+.91f*warp;
        float side=max(0.f,u)*sin(px-3.53f*t)+max(0.f,-u)*sin(px+3.53f*t);
        float down=max(0.f,v)*sin(pz-3.17f*t)+max(0.f,-v)*sin(pz+3.17f*t);
        float packet=(side+down)/rate;
        float crosswave=sin(2.77f*x-1.89f*z+warp+2.71f*t);
        float rough=.44f+.56f*fast;
        float stream=rough*(.041f*packet+.019f*crosswave+.035f*boil+.012f*ripples);
        run+=river*(stream-run);
    }
    // Short wind waves break on the shoreface long before the swell does.
    float shoal=.25f+.75f*coastFade((depth-1.f)*.2f);
    float limit=max(.0f,min(depth*.37f,.12f+.1f*depth));
    return wet*clamp(wave*(exposure>.18f?shoal:1.f)+run*min(1.f,amplitude+fast),-limit,limit);
}
