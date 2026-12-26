// What the opaque pass leaves in the surface target for the passes after it, in 64 bits: the normal, the shares
// of the pixel's light that are ambient and from its strongest local light, that light, and the diffuse color.
#ifndef ENGINE_SURFACE_PACK_GLSL
#define ENGINE_SURFACE_PACK_GLSL

struct SurfaceData {
    vec3 normal;
    float ambientShare;
    float localShare;
    uint localLight;  // Among the lights of the pixel's cell.
    vec3 diffuse;
};

vec2 octahedralEncode(vec3 n) {
    n /= abs(n.x) + abs(n.y) + abs(n.z);
    vec2 signs = vec2(n.x >= 0.0 ? 1.0 : -1.0, n.y >= 0.0 ? 1.0 : -1.0);
    return n.z >= 0.0 ? n.xy : (1.0 - abs(n.yx)) * signs;
}

vec3 octahedralDecode(vec2 e) {
    vec3 n = vec3(e, 1.0 - abs(e.x) - abs(e.y));
    if (n.z < 0.0)
        n.xy = (1.0 - abs(n.yx)) * vec2(n.x >= 0.0 ? 1.0 : -1.0, n.y >= 0.0 ? 1.0 : -1.0);
    return normalize(n);
}

uvec2 packSurface(SurfaceData surface) {
    uvec2 direction = uvec2(round((octahedralEncode(surface.normal) * 0.5 + 0.5) * 4094.0));
    // Square roots spend the few bits where the eye needs them.
    uvec3 tint = uvec3(round(sqrt(clamp(surface.diffuse, 0.0, 1.0)) * vec3(127.0, 127.0, 63.0)));
    // A trace of ambient light must not round to none, which means unlit.
    uint ambient = surface.ambientShare > 0.0 ? max(uint(round(min(surface.ambientShare, 1.0) * 255.0)), 1u) : 0u;
    return uvec2(direction.x | direction.y << 12u | ambient << 24u,
        uint(round(clamp(surface.localShare, 0.0, 1.0) * 127.0)) | min(surface.localLight, 31u) << 7u
            | tint.r << 12u | tint.g << 19u | tint.b << 26u);
}

vec3 unpackNormal(uint first) {
    return octahedralDecode(vec2(first & 4095u, first >> 12u & 4095u) / 2047.0 - 1.0);
}

SurfaceData unpackSurface(uvec2 packed) {
    vec3 tint = vec3(packed.y >> 12u & 127u, packed.y >> 19u & 127u, packed.y >> 26u) / vec3(127.0, 127.0, 63.0);
    return SurfaceData(unpackNormal(packed.x), float(packed.x >> 24u) / 255.0, float(packed.y & 127u) / 127.0,
        packed.y >> 7u & 31u, tint * tint);
}

#endif
