#version 460
#extension GL_EXT_nonuniform_qualifier : require
#extension GL_GOOGLE_include_directive : require

// basic.frag for scenes with screen-space reflections: smooth surfaces also leave what they reflect.
#define ENGINE_GLOSS
#include "mesh/surface.glsl"
