// Probes that follow the scene (src/render/frame/live_probes.hpp). Each keeps the surfaces seen from it as six cube
// faces of 8 x 8 cells, which relight.comp lights again and again.

const uint faceCells = 8u;
const uint cellsPerProbe = 6u * faceCells * faceCells;
const uint captureSize = 32u;

// Probe states.
const uint captured = 1u;
const uint valid = 2u;  // Not inside geometry.
const uint lit = 4u;    // Has light of its own to blend from.

struct Cell {
    uint albedo;    // RGB, and the share of the cell that shows front faces.
    uint normal;    // Octahedral, 12 bits each, and the share that shows the sky.
    uint emissive;  // Shared exponent.
    float distance;
};

layout(set = 1, binding = 3, std430) buffer Cells { Cell cells[]; };
layout(set = 1, binding = 4, std430) buffer Irradiance { uvec2 irradianceTexels[]; };  // As in the probe textures.
layout(set = 1, binding = 5, std430) buffer Visibility { uvec2 visibilityTexels[]; };
layout(set = 1, binding = 6, std430) buffer States { uint states[]; };

// Faces in +X, -X, +Y, -Y, +Z, -Z order: the columns point right, up and forward.
mat3 faceAxes(uint face) {
    const vec3 forward = vec3(face == 0u ? 1.0 : face == 1u ? -1.0 : 0.0, face == 2u ? 1.0 : face == 3u ? -1.0 : 0.0,
        face == 4u ? 1.0 : face == 5u ? -1.0 : 0.0);
    const vec3 up = face == 2u || face == 3u ? vec3(0.0, 0.0, 1.0) : vec3(0.0, 1.0, 0.0);
    return mat3(cross(forward, up), up, forward);
}

// plane: from -1 to 1 across a face, downwards in y. Not normalized: one long along the face's axis.
vec3 faceDirection(uint face, vec2 plane) {
    return faceAxes(face) * vec3(plane.x, -plane.y, 1.0);
}

vec2 cellPlane(uint cell) {
    return (vec2(cell % faceCells, cell / faceCells) + 0.5) / float(faceCells) * 2.0 - 1.0;
}

float cellSolidAngle(vec2 plane) {
    return 4.0 / float(faceCells * faceCells) * pow(1.0 + dot(plane, plane), -1.5);
}
