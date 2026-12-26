#version 460

layout(location = 0) out vec2 uv;

void main() {
    vec2 vertex = vec2(float((gl_VertexIndex << 1) & 2), float(gl_VertexIndex & 2));
    uv = vertex;
    gl_Position = vec4(vertex * 2.0 - 1.0, 0.0, 1.0);
}
