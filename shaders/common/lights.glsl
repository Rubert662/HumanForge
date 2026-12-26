// The view's local lights and the grid that tells which of them reach a pixel (src/render/frame/lights.hpp).
layout(set = 0, binding = 31, std430) readonly buffer LocalLights { LocalLight localLights[]; };
layout(set = 0, binding = 32, std430) readonly buffer LightCells { uint lightCells[]; };

const uvec3 lightGrid = uvec3(24u, 14u, 32u);

// The first entry and number of entries of the cell at a pixel whose depth buffer value is given.
uvec2 lightsAt(vec2 pixel, float depthValue) {
    const float depth = frame.clip.x * frame.clip.y / (frame.clip.y - depthValue * (frame.clip.y - frame.clip.x));
    const uvec2 tile = min(uvec2(pixel * frame.lightSlices.zw * vec2(lightGrid.xy)), lightGrid.xy - 1u);
    const uint slice = uint(clamp(log2(max(depth, frame.lightSlices.x) / frame.lightSlices.x) * frame.lightSlices.y,
        0.0, float(lightGrid.z - 1u)));
    const uint cell = lightCells[(slice * lightGrid.y + tile.y) * lightGrid.x + tile.x];
    return uvec2(cell >> 8u, cell & 255u);
}
LocalLight lightEntry(uint entry) { return localLights[lightCells[entry]]; }
