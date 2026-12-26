#ifndef ENGINE_FRAME_GLSL
#define ENGINE_FRAME_GLSL

struct LocalLight {
    vec4 positionRange;
    vec4 radiance;
    vec4 directionOuter;
    vec4 cone;
    vec4 shadow; // Depth bias scale, normal-offset scale, near plane, shadow strength.
};

const uint localShadowSlots = 24u;
const float pointFaceTangent = 1.06;

struct ReflectionBox {
    vec4 position;      // Where the capture was taken; w: enabled.
    vec4 minimum;       // Box the capture is projected onto; w: metres over which it fades out around it.
    vec4 maximum;
    uvec4 slots[2];     // Five roughness levels, as environmentSlots.
    vec4 irradiance[9]; // SH irradiance of the capture, for reflection occlusion; first three w: the probes' light back then.
};

layout(set = 0, binding = 1, std140) uniform Frame {
    mat4 viewProjection;
    vec4 toLight;
    vec4 radiance;
    vec4 clip;
    mat4 inverseViewProjection; // Camera-relative world coordinates.
    vec4 cameraPosition;
    mat4 shadowMatrix[4];
    vec4 cascadeEnds;
    vec4 shadowTexel;
    vec4 irradiance[9];
    uvec4 environmentSlots[2];
    mat4 historyViewProjection;
    vec4 atmosphere;
    vec4 windHistory;
    vec4 emitter;
    vec4 particleColor;
    vec4 lightSlices;  // Depth slices of the light grid: slice = log2(depth / x) * y. zw: one over the image size.
    vec4 waterMinimum;
    vec4 waterMaximum;
    vec4 waterExtinction;
    vec4 waterScatter;
    vec4 waterHeights[128];
    vec4 waterSplash;
    vec4 waterSplashControls;
    uvec4 waterProbe;
    vec4 waterFloor[8];
    mat4 spotShadowMatrices[localShadowSlots];
    vec4 indirectSettings;
    vec4 waterOptics;
    vec4 glazingCenter;
    vec4 glazingAcross;
    vec4 glazingUp;
    vec4 probeMinimum; // w: probes enabled.
    vec4 probeSpacing; // w: probe intensity.
    uvec4 probeCounts; // w: for live probes the row of their texture that tells how reflection captures changed.
    uvec4 probeSlots;  // Irradiance slot, visibility slot, probes per texture row, skin micro-detail slot.
    mat4 temporalHistory; // Current stable clip space to previous stable clip space.
    vec4 temporalJitter;  // This frame's jitter in UV units, history valid, w: 1 + frame index under TAA, else 0.
    ReflectionBox reflections[8]; // Local reflection captures, largest box first, each over those before it.
    vec4 gradeTone;  // x: tone mapper (0 ACES, 1 AgX, 2 GT), y: black point, z: contrast, w: vibrance.
    vec4 gradeCurve; // GT toe, shoulder, linear start, linear length.
    vec4 gradeLift;  // w: lift/gamma/gain differ from neutral.
    vec4 gradeGamma;
    vec4 gradeGain;
    mat4 gradeBalance; // White balance in linear sRGB (upper 3x3).
    vec4 trailAxes[4];   // bow xz and forward xz
    vec4 trailShapes[4]; // half beam, trail length, strength, reserved
    vec4 chartGrid; // origin XZ, reciprocal spacing, side length (zero disables chart)
    vec4 cloudVolume; // simulated cloud box width, depth, height (m); w: blend toward newer state (x zero: off, and y is the noise sky's cirrus)
    vec4 cloudWind;   // wind carrying the clouds: xy at the ground, zw at the tropopause (m/s)
    vec4 cloudClock;  // x: seconds between states, y: tropopause height (m), z: cloud clock (s)
                      // A noise layer instead: xy its offset (m), z its morph, w the strength of its shadows; cloudWind.zw then: m/s of that offset
    mat4 farShadowMatrices[2];
    vec4 farShadow;   // xy: metres per texel of the far sun maps, z: whether they are in use,
                      // w: how far simplified surfaces may be off per metre of distance
    vec4 bounce;      // Light between surfaces on screen. x: strength, y: reach in metres,
                      // z: whether the half-resolution ambient passes ran
    vec4 screenReflections; // x: strength, zero without them, y: reach in metres, z: image heights per unit of slope
    vec4 volume;      // Lit fog. x: share of light lost per metre, zero without it, y: how much it scatters onward,
                      // z: height in metres above which it thins out, w: by how much per metre
    vec4 volumeTint;  // w: how far from the camera it reaches, in metres
    vec4 hazeTint;    // w: how much of the distance haze's colour it makes up, against the sky's own
    vec4 hazeShape;   // x: share by which the haze thins out per metre of height
    vec4 transport;   // probe leak reduction, sun contact, contact reach, horizon scattering
    vec4 finish;      // glazing reflection, absorption, rough diffuse, directional specular occlusion
    vec4 weather;     // wetness, puddles, rain, seconds
    vec4 skySun;      // toward the real sun, also below the horizon; w: its strength above the air, zero for the simple sky
    vec4 skyGlow;     // the sky's own light at night overhead; w: share of the sky the clouds cover
    vec4 skyEdge;     // and near the horizon
    vec4 cloudSun;    // sunlight where the clouds are
    vec4 breeze;      // how far the gusts have crossed the ground (m), now and in the last frame
    vec4 before;      // x: the last frame's seconds (as weather.w), y: how wide a pixel is one metre away.
} frame;

// Subtract the eye before rotating. At kilometre offsets, independently
// computing clip.z and clip.w from translated rows loses millimetre relief.
// All mesh passes share this RH, zero-to-one projection.
vec4 cameraClip(vec3 world) {
    precise vec4 p = frame.viewProjection * vec4(world - frame.cameraPosition.xyz, 0.0);
    precise float depth = (p.w - frame.clip.x) * (frame.clip.y / (frame.clip.y - frame.clip.x));
    return vec4(p.xy, depth, p.w);
}

// What the motion target holds for a surface that sways in the wind: from its place on the screen to the last frame's, and a
// one that tells it from an object that moved by itself. Surfaces that stand still leave `stoodStill`.
const vec4 stoodStill = vec4(100.0, 100.0, 0.0, 0.0);
vec4 swayMotion(vec3 world, vec3 cameFrom) {
    vec4 now = cameraClip(world), then = cameraClip(world + cameFrom);
    now.xy -= frame.temporalJitter.xy * 2.0 * now.w;
    then.xy -= frame.temporalJitter.xy * 2.0 * then.w;
    then = frame.temporalHistory * then;
    return then.w > 0.0 ? vec4((then.xy / then.w - now.xy / now.w) * 0.5, 1.0, 0.0) : stoodStill;
}

const float pi = 3.14159265358979323846;

vec2 sphereUv(vec3 direction) {
    return vec2(atan(direction.z, direction.x) / (2.0 * pi) + 0.5,
        acos(clamp(direction.y, -1.0, 1.0)) / pi);
}

#endif
