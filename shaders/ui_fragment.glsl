#version 330 core

out vec4 FragColor;
in vec2 TexCoord;

uniform sampler2D uiTexture;
uniform float transparency;
uniform bool useColor;
uniform vec3 solidColor;

void main()
{
    if (useColor) {
        FragColor = vec4(solidColor, transparency);
    } else {
        vec4 texColor = texture(uiTexture, TexCoord);
        FragColor = vec4(texColor.rgb, texColor.a * transparency);
    }
}
