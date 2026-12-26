#version 460
#extension GL_EXT_nonuniform_qualifier : require
#extension GL_GOOGLE_include_directive : require

// Meshes fading at their draw distance, blended over the finished scene.
#define ENGINE_LATE
#include "mesh/surface.glsl"
