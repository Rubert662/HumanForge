// Rods, wires and rails thinner than a pixel would be hit in one frame and missed in the next. Their vertices carry their radius
// (bits 22 to 29 of the material word, see measureThin in renderer.cpp) and move out along their normals until the part is about a
// pixel wide. Every pass that draws them for the camera calls this alike. Include after frame.glsl and scene_data.glsl.
vec3 thickened(vec3 world, Instance instance, vec2 normal, uint material) {
    const uint code = (material >> 22u) & 0xFFu;
    if (code == 0u)
        return world;
    const float radius = 0.0004 * exp2(float(code) / 40.0);
    const float wanted = 0.55 * frame.before.y * max(cameraClip(world).w, 0.0);
    const mat3 linear = transpose(mat3(instance.rows[0].xyz, instance.rows[1].xyz, instance.rows[2].xyz));
    // Never more than some times its own size: far away it may fade, not turn into a pipe.
    return world + normalize(linear * unpackDirection(normal)) * clamp(wanted - radius, 0.0, 5.0 * radius);
}
