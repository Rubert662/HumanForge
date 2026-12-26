// Foliage in the wind. Materials tagged {"chatengine_surface": "foliage"} set bit 30 of their vertices' material
// word; their vertices lean with slow gusts and flutter, more the higher they stand over the object's origin.
// Include after frame.glsl and scene_data.glsl. The depth prepass and the shading pass call it alike.
vec3 swayedAt(vec3 world, Instance instance, uint material, float seconds) {
    if ((material & 0x40000000u) == 0u)
        return world;
    const vec2 wind = frame.cloudWind.xy;
    const float speed = length(wind);
    const vec2 heading = speed > 0.01 ? wind / speed : vec2(0.8, 0.6);
    const float strength = clamp(0.55 + speed * 0.05 + frame.weather.z * 0.8, 0.0, 2.2);
    const float height = max(world.y - instance.rows[1].w, 0.0);
    const float gust = 0.5 + 0.5 * sin(seconds * 0.85 - dot(world.xz, heading) * 0.11)
        * sin(seconds * 0.37 + world.x * 0.043 + world.z * 0.031);
    const float phase = dot(world, vec3(1.7, 2.1, 1.9));
    world.xz += heading * (gust * strength * min(height * 0.014, 0.14));
    world += vec3(sin(seconds * 3.3 + phase), 0.6 * sin(seconds * 2.7 + phase * 1.31), cos(seconds * 2.9 + phase * 1.17))
        * (0.016 * strength * (0.35 + gust) * smoothstep(0.02, 0.6, height));
    return world;
}
vec3 swayed(vec3 world, Instance instance, uint material) { return swayedAt(world, instance, material, frame.weather.w); }
