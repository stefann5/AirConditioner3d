#version 330 core

out vec4 FragColor;

in vec3 FragPos;
in vec3 Normal;
in vec2 TexCoord;

// Material properties
uniform vec3 objectColor;
uniform float alpha;
uniform bool useTexture;
uniform sampler2D texture1;

// Light properties
uniform vec3 lightPos;
uniform vec3 lightColor;
uniform float ambientStrength;
uniform float diffuseStrength;
uniform float specularStrength;
uniform float shininess;

// Additional lamp light (red light on AC)
uniform bool lampOn;
uniform vec3 lampPos;
uniform vec3 lampColor;

// Camera position for specular
uniform vec3 viewPos;

// Emission for self-illumination
uniform bool isEmissive;
uniform vec3 emissionColor;

void main()
{
    vec3 baseColor;
    float baseAlpha = alpha;
    
    if (useTexture) {
        vec4 texColor = texture(texture1, TexCoord);
        baseColor = texColor.rgb;
        baseAlpha = texColor.a * alpha;
    } else {
        baseColor = objectColor;
    }
    
    if (isEmissive) {
        FragColor = vec4(emissionColor, baseAlpha);
        return;
    }
    
    // Ambient
    vec3 ambient = ambientStrength * lightColor;
    
    // Diffuse
    vec3 norm = normalize(Normal);
    vec3 lightDir = normalize(lightPos - FragPos);
    float diff = max(dot(norm, lightDir), 0.0);
    vec3 diffuse = diffuseStrength * diff * lightColor;
    
    // Specular
    vec3 viewDir = normalize(viewPos - FragPos);
    vec3 reflectDir = reflect(-lightDir, norm);
    float spec = pow(max(dot(viewDir, reflectDir), 0.0), shininess);
    vec3 specular = specularStrength * spec * lightColor;
    
    vec3 result = (ambient + diffuse + specular) * baseColor;
    
    // Add lamp light contribution if lamp is on
    if (lampOn) {
        vec3 lampDir = normalize(lampPos - FragPos);
        float lampDiff = max(dot(norm, lampDir), 0.0);
        float lampDist = length(lampPos - FragPos);
        float attenuation = 1.0 / (1.0 + 0.09 * lampDist + 0.032 * lampDist * lampDist);
        vec3 lampContrib = lampColor * lampDiff * attenuation * 0.5;
        result += lampContrib * baseColor;
    }
    
    FragColor = vec4(result, baseAlpha);
}
