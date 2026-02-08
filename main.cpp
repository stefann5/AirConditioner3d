/**
 * 3D Air Conditioner Simulation
 * OpenGL 3.3+ Programmable Pipeline
 * 
 * Student: Stefan Nikolic
 * Index: SV 5/2022
 */

#define _CRT_SECURE_NO_WARNINGS
#include <GL/glew.h>
#include <GLFW/glfw3.h>

#include <iostream>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include <cmath>
#include <chrono>
#include <thread>
#include <cstdlib>
#include <ctime>

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

// GLM for math operations
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>

// Window dimensions
int SCREEN_WIDTH = 1920;
int SCREEN_HEIGHT = 1080;

// Frame limiter
const double TARGET_FPS = 75.0;
const double TARGET_FRAME_TIME = 1.0 / TARGET_FPS;

// Camera
glm::vec3 cameraPos = glm::vec3(0.0f, 1.5f, 5.0f);
glm::vec3 cameraFront = glm::vec3(0.0f, 0.0f, -1.0f);
glm::vec3 cameraUp = glm::vec3(0.0f, 1.0f, 0.0f);
float yaw = -90.0f;
float pitch = 0.0f;
float lastX = SCREEN_WIDTH / 2.0f;
float lastY = SCREEN_HEIGHT / 2.0f;
bool firstMouse = true;
float sensitivity = 0.1f;

// Settings toggles
bool depthTestEnabled = true;
bool cullFaceEnabled = true;

// AC state
bool acOn = false;
bool lidOpen = false;
float lidAngle = 0.0f;
const float LID_MAX_ANGLE = 45.0f;

// Basin state
float basinWaterLevel = 0.0f;
const float BASIN_MAX_WATER = 1.0f;
bool basinFull = false;
bool holdingBasin = false;
bool basinEmptied = false;

// Temperature system
int desiredTemp = 24;
float measuredTemp = 30.0f;
const float TEMP_CHANGE_RATE = 1.0f;
const int MIN_TEMP = -10;
const int MAX_TEMP = 40;

// Droplet system
struct Droplet {
    glm::vec3 position;
    float speed;
    bool active;
};
std::vector<Droplet> droplets;
const int MAX_DROPLETS = 50;
float dropletSpawnTimer = 0.0f;
const float DROPLET_SPAWN_INTERVAL = 0.15f;

// Object positions
glm::vec3 acPosition = glm::vec3(0.0f, 2.0f, -3.0f);
glm::vec3 basinPosition = glm::vec3(0.0f, 0.0f, -2.5f);
glm::vec3 basinOriginalPosition = glm::vec3(0.0f, 0.0f, -2.5f);
glm::vec3 toiletPosition = glm::vec3(0.0f, 0.0f, -4.5f);
glm::vec3 toilet2Position = glm::vec3(0.0f, 0.0f, 7.0f);
glm::vec3 lampPosition;

// Shader program IDs
GLuint mainShader;
GLuint uiShader;

// VAO/VBO IDs
GLuint cubeVAO, cubeVBO;
GLuint cylinderVAO, cylinderVBO, cylinderEBO;
GLuint sphereVAO, sphereVBO, sphereEBO;
GLuint quadVAO, quadVBO;
GLuint uiVAO, uiVBO;
GLuint crosshairVAO, crosshairVBO;

// Texture IDs
GLuint studentInfoTexture;

// Geometry counts
int cylinderIndexCount = 0;
int cylinderOpenIndexCount = 0;
int sphereIndexCount = 0;

// Function prototypes
void framebuffer_size_callback(GLFWwindow* window, int width, int height);
void mouse_callback(GLFWwindow* window, double xpos, double ypos);
void mouse_button_callback(GLFWwindow* window, int button, int action, int mods);
void key_callback(GLFWwindow* window, int key, int scancode, int action, int mods);
void processInput(GLFWwindow* window, float deltaTime);
GLuint loadShader(const char* vertexPath, const char* fragmentPath);
std::string readFile(const char* filePath);
void setupGeometry();
void setupCube();
void setupCylinder(int segments);
void setupSphere(int sectors, int stacks);
void setupUI();
GLuint createStudentInfoTexture();
void renderScene(GLuint shader, float deltaTime);
void renderCube(GLuint shader, glm::vec3 position, glm::vec3 scale, glm::vec3 color, float alpha = 1.0f);
void renderCylinder(GLuint shader, glm::vec3 position, glm::vec3 scale, glm::vec3 color, float alpha = 1.0f, bool openTop = false);
void renderSphere(GLuint shader, glm::vec3 position, float radius, glm::vec3 color, float alpha = 1.0f);
void renderAC(GLuint shader);
void renderBasin(GLuint shader);
void renderToilet(GLuint shader, glm::vec3 pos, float facing = 1.0f);
void renderRemote(GLuint shader);
void renderDroplets(GLuint shader);
void updateDroplets(float deltaTime);
void renderUI(GLuint shader);
void setupCrosshair();
void renderCrosshair(GLuint shader);
bool isLookingAtLamp();
bool isLookingAtBasin();
float getAngleFromAC();
void setShaderMaterial(GLuint shader, glm::vec3 color, float alpha, bool isEmissive = false, glm::vec3 emission = glm::vec3(0.0f));
void renderScreenCube(GLuint shader, glm::vec3 position, glm::vec3 scale, glm::vec3 color);
void renderDigit3D(GLuint shader, int digit, glm::vec3 pos, float scale, glm::vec3 color);
void renderTemperature3D(GLuint shader, int temp, glm::vec3 pos, float scale, glm::vec3 color);
void renderStatusIcon(GLuint shader, glm::vec3 pos, float scale, int desiredT, int measuredT);
void renderScreens(GLuint shader);

int main()
{
    // Initialize random seed
    srand(static_cast<unsigned int>(time(nullptr)));
    
    // Initialize GLFW
    if (!glfwInit()) {
        std::cerr << "Failed to initialize GLFW" << std::endl;
        return -1;
    }
    
    // Configure GLFW
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
    
    // Get primary monitor for fullscreen
    GLFWmonitor* monitor = glfwGetPrimaryMonitor();
    const GLFWvidmode* mode = glfwGetVideoMode(monitor);
    SCREEN_WIDTH = mode->width;
    SCREEN_HEIGHT = mode->height;
    
    // Create fullscreen window
    GLFWwindow* window = glfwCreateWindow(SCREEN_WIDTH, SCREEN_HEIGHT, "3D Air Conditioner - OpenGL", monitor, nullptr);
    if (!window) {
        std::cerr << "Failed to create GLFW window" << std::endl;
        glfwTerminate();
        return -1;
    }
    
    glfwMakeContextCurrent(window);
    glfwSetFramebufferSizeCallback(window, framebuffer_size_callback);
    glfwSetCursorPosCallback(window, mouse_callback);
    glfwSetMouseButtonCallback(window, mouse_button_callback);
    glfwSetKeyCallback(window, key_callback);
    
    // Capture mouse
    glfwSetInputMode(window, GLFW_CURSOR, GLFW_CURSOR_DISABLED);
    
    // Initialize GLEW
    glewExperimental = GL_TRUE;
    if (glewInit() != GLEW_OK) {
        std::cerr << "Failed to initialize GLEW" << std::endl;
        return -1;
    }
    
    // Print OpenGL version
    std::cout << "OpenGL Version: " << glGetString(GL_VERSION) << std::endl;
    
    // Configure OpenGL state
    glEnable(GL_DEPTH_TEST);
    glEnable(GL_CULL_FACE);
    glCullFace(GL_BACK);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    
    // Load shaders
    mainShader = loadShader("shaders/vertex.glsl", "shaders/fragment.glsl");
    uiShader = loadShader("shaders/ui_vertex.glsl", "shaders/ui_fragment.glsl");
    
    if (mainShader == 0 || uiShader == 0) {
        std::cerr << "Failed to load shaders" << std::endl;
        return -1;
    }
    
    // Setup geometry
    setupGeometry();
    setupUI();
    setupCrosshair();
    
    // Create student info texture
    studentInfoTexture = createStudentInfoTexture();
    
    // Initialize lamp position (on front of AC)
    lampPosition = acPosition + glm::vec3(0.4f, -0.2f, 0.25f);
    
    // Initialize droplets
    droplets.resize(MAX_DROPLETS);
    for (auto& d : droplets) {
        d.active = false;
    }
    
    // Timing
    auto lastTime = std::chrono::high_resolution_clock::now();
    
    // Main loop
    while (!glfwWindowShouldClose(window)) {
        auto currentTime = std::chrono::high_resolution_clock::now();
        float deltaTime = std::chrono::duration<float>(currentTime - lastTime).count();
        lastTime = currentTime;
        
        // Process input
        processInput(window, deltaTime);
        
        // Update
        // Update lid animation
        if (acOn && lidAngle < LID_MAX_ANGLE) {
            lidAngle += 60.0f * deltaTime;
            if (lidAngle > LID_MAX_ANGLE) lidAngle = LID_MAX_ANGLE;
        } else if (!acOn && lidAngle > 0.0f) {
            lidAngle -= 60.0f * deltaTime;
            if (lidAngle < 0.0f) lidAngle = 0.0f;
        }
        
        // Update temperature
        if (acOn) {
            if (measuredTemp < (float)desiredTemp) {
                measuredTemp += TEMP_CHANGE_RATE * deltaTime;
                if (measuredTemp > (float)desiredTemp) measuredTemp = (float)desiredTemp;
            } else if (measuredTemp > (float)desiredTemp) {
                measuredTemp -= TEMP_CHANGE_RATE * deltaTime;
                if (measuredTemp < (float)desiredTemp) measuredTemp = (float)desiredTemp;
            }
        }

        // Update droplets
        if (acOn && !basinFull) {
            updateDroplets(deltaTime);
        }
        
        // Apply settings
        if (depthTestEnabled) {
            glEnable(GL_DEPTH_TEST);
        } else {
            glDisable(GL_DEPTH_TEST);
        }
        
        if (cullFaceEnabled) {
            glEnable(GL_CULL_FACE);
        } else {
            glDisable(GL_CULL_FACE);
        }
        
        // Render
        glClearColor(0.1f, 0.1f, 0.15f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        
        renderScene(mainShader, deltaTime);
        
        // Render UI overlay
        glDisable(GL_DEPTH_TEST);
        renderUI(uiShader);
        renderCrosshair(uiShader);
        if (depthTestEnabled) glEnable(GL_DEPTH_TEST);
        
        // Swap buffers
        glfwSwapBuffers(window);
        glfwPollEvents();
        
        // Frame limiting
        auto frameEnd = std::chrono::high_resolution_clock::now();
        double frameTime = std::chrono::duration<double>(frameEnd - currentTime).count();
        if (frameTime < TARGET_FRAME_TIME) {
            std::this_thread::sleep_for(std::chrono::duration<double>(TARGET_FRAME_TIME - frameTime));
        }
    }
    
    // Cleanup
    glDeleteVertexArrays(1, &cubeVAO);
    glDeleteBuffers(1, &cubeVBO);
    glDeleteVertexArrays(1, &cylinderVAO);
    glDeleteBuffers(1, &cylinderVBO);
    glDeleteBuffers(1, &cylinderEBO);
    glDeleteVertexArrays(1, &sphereVAO);
    glDeleteBuffers(1, &sphereVBO);
    glDeleteBuffers(1, &sphereEBO);
    glDeleteVertexArrays(1, &uiVAO);
    glDeleteBuffers(1, &uiVBO);
    glDeleteTextures(1, &studentInfoTexture);
    glDeleteProgram(mainShader);
    glDeleteProgram(uiShader);
    
    glfwTerminate();
    return 0;
}

void framebuffer_size_callback(GLFWwindow* window, int width, int height)
{
    SCREEN_WIDTH = width;
    SCREEN_HEIGHT = height;
    glViewport(0, 0, width, height);
}

void mouse_callback(GLFWwindow* window, double xpos, double ypos)
{
    if (firstMouse) {
        lastX = static_cast<float>(xpos);
        lastY = static_cast<float>(ypos);
        firstMouse = false;
    }
    
    float xoffset = static_cast<float>(xpos) - lastX;
    float yoffset = lastY - static_cast<float>(ypos);
    lastX = static_cast<float>(xpos);
    lastY = static_cast<float>(ypos);
    
    xoffset *= sensitivity;
    yoffset *= sensitivity;
    
    yaw += xoffset;
    pitch += yoffset;
    
    if (pitch > 89.0f) pitch = 89.0f;
    if (pitch < -89.0f) pitch = -89.0f;
    
    glm::vec3 front;
    front.x = cos(glm::radians(yaw)) * cos(glm::radians(pitch));
    front.y = sin(glm::radians(pitch));
    front.z = sin(glm::radians(yaw)) * cos(glm::radians(pitch));
    cameraFront = glm::normalize(front);
}

void mouse_button_callback(GLFWwindow* window, int button, int action, int mods)
{
    if (button == GLFW_MOUSE_BUTTON_LEFT && action == GLFW_PRESS) {
        // Check if looking at lamp to toggle AC
        if (!holdingBasin && isLookingAtLamp()) {
            if (!acOn && !basinFull) {
                acOn = true;
                std::cout << "AC turned ON" << std::endl;
            } else if (acOn) {
                acOn = false;
                // Clear all droplets when AC turns off
                for (auto& droplet : droplets) {
                    droplet.active = false;
                }
                std::cout << "AC turned OFF" << std::endl;
            }
        }
        
        // Check if looking at basin to pick it up (only when AC is off and basin is full)
        if (!holdingBasin && !acOn && basinFull && isLookingAtBasin()) {
            holdingBasin = true;
            std::cout << "Picked up basin" << std::endl;
        }
    }
}

void key_callback(GLFWwindow* window, int key, int scancode, int action, int mods)
{
    if (key == GLFW_KEY_ESCAPE && action == GLFW_PRESS) {
        glfwSetWindowShouldClose(window, true);
    }
    
    if (key == GLFW_KEY_F1 && action == GLFW_PRESS) {
        depthTestEnabled = !depthTestEnabled;
        std::cout << "Depth test: " << (depthTestEnabled ? "ON" : "OFF") << std::endl;
    }
    
    if (key == GLFW_KEY_F2 && action == GLFW_PRESS) {
        cullFaceEnabled = !cullFaceEnabled;
        std::cout << "Backface culling: " << (cullFaceEnabled ? "ON" : "OFF") << std::endl;
    }
    
    if ((key == GLFW_KEY_UP) && (action == GLFW_PRESS || action == GLFW_REPEAT)) {
        if (acOn && desiredTemp < MAX_TEMP) {
            desiredTemp++;
            std::cout << "Desired temp: " << desiredTemp << "C" << std::endl;
        }
    }

    if ((key == GLFW_KEY_DOWN) && (action == GLFW_PRESS || action == GLFW_REPEAT)) {
        if (acOn && desiredTemp > MIN_TEMP) {
            desiredTemp--;
            std::cout << "Desired temp: " << desiredTemp << "C" << std::endl;
        }
    }

    if (key == GLFW_KEY_SPACE && action == GLFW_PRESS) {
        if (holdingBasin) {
            float angle = getAngleFromAC();
            // Check if facing away from AC (~180 degrees)
            if (angle > 135.0f && angle < 225.0f) {
                basinEmptied = true;
                basinWaterLevel = 0.0f;
                basinFull = false;
                std::cout << "Basin emptied!" << std::endl;
            }
            // Check if facing AC to return basin
            else if ((angle < 45.0f || angle > 315.0f) && basinEmptied) {
                holdingBasin = false;
                basinEmptied = false;
                basinPosition = basinOriginalPosition;
                std::cout << "Basin returned to original position" << std::endl;
            }
        }
    }
}

void processInput(GLFWwindow* window, float deltaTime)
{
    float cameraSpeed = 2.5f * deltaTime;
    
    if (glfwGetKey(window, GLFW_KEY_W) == GLFW_PRESS)
        cameraPos += cameraSpeed * cameraFront;
    if (glfwGetKey(window, GLFW_KEY_S) == GLFW_PRESS)
        cameraPos -= cameraSpeed * cameraFront;
    if (glfwGetKey(window, GLFW_KEY_A) == GLFW_PRESS)
        cameraPos -= glm::normalize(glm::cross(cameraFront, cameraUp)) * cameraSpeed;
    if (glfwGetKey(window, GLFW_KEY_D) == GLFW_PRESS)
        cameraPos += glm::normalize(glm::cross(cameraFront, cameraUp)) * cameraSpeed;
}

std::string readFile(const char* filePath)
{
    std::ifstream file(filePath);
    if (!file.is_open()) {
        std::cerr << "Failed to open file: " << filePath << std::endl;
        return "";
    }
    
    std::stringstream buffer;
    buffer << file.rdbuf();
    return buffer.str();
}

GLuint loadShader(const char* vertexPath, const char* fragmentPath)
{
    std::string vertexCode = readFile(vertexPath);
    std::string fragmentCode = readFile(fragmentPath);
    
    if (vertexCode.empty() || fragmentCode.empty()) {
        return 0;
    }
    
    const char* vShaderCode = vertexCode.c_str();
    const char* fShaderCode = fragmentCode.c_str();
    
    GLuint vertex, fragment;
    int success;
    char infoLog[512];
    
    // Vertex shader
    vertex = glCreateShader(GL_VERTEX_SHADER);
    glShaderSource(vertex, 1, &vShaderCode, nullptr);
    glCompileShader(vertex);
    glGetShaderiv(vertex, GL_COMPILE_STATUS, &success);
    if (!success) {
        glGetShaderInfoLog(vertex, 512, nullptr, infoLog);
        std::cerr << "Vertex shader compilation failed: " << infoLog << std::endl;
        return 0;
    }
    
    // Fragment shader
    fragment = glCreateShader(GL_FRAGMENT_SHADER);
    glShaderSource(fragment, 1, &fShaderCode, nullptr);
    glCompileShader(fragment);
    glGetShaderiv(fragment, GL_COMPILE_STATUS, &success);
    if (!success) {
        glGetShaderInfoLog(fragment, 512, nullptr, infoLog);
        std::cerr << "Fragment shader compilation failed: " << infoLog << std::endl;
        return 0;
    }
    
    // Link program
    GLuint program = glCreateProgram();
    glAttachShader(program, vertex);
    glAttachShader(program, fragment);
    glLinkProgram(program);
    glGetProgramiv(program, GL_LINK_STATUS, &success);
    if (!success) {
        glGetProgramInfoLog(program, 512, nullptr, infoLog);
        std::cerr << "Shader program linking failed: " << infoLog << std::endl;
        return 0;
    }
    
    glDeleteShader(vertex);
    glDeleteShader(fragment);
    
    return program;
}

void setupGeometry()
{
    setupCube();
    setupCylinder(32);
    setupSphere(32, 16);
}

void setupCube()
{
    float vertices[] = {
        // positions          // normals           // tex coords
        // Back face
        -0.5f, -0.5f, -0.5f,  0.0f,  0.0f, -1.0f,  0.0f, 0.0f,
         0.5f,  0.5f, -0.5f,  0.0f,  0.0f, -1.0f,  1.0f, 1.0f,
         0.5f, -0.5f, -0.5f,  0.0f,  0.0f, -1.0f,  1.0f, 0.0f,
         0.5f,  0.5f, -0.5f,  0.0f,  0.0f, -1.0f,  1.0f, 1.0f,
        -0.5f, -0.5f, -0.5f,  0.0f,  0.0f, -1.0f,  0.0f, 0.0f,
        -0.5f,  0.5f, -0.5f,  0.0f,  0.0f, -1.0f,  0.0f, 1.0f,
        
        // Front face
        -0.5f, -0.5f,  0.5f,  0.0f,  0.0f,  1.0f,  0.0f, 0.0f,
         0.5f, -0.5f,  0.5f,  0.0f,  0.0f,  1.0f,  1.0f, 0.0f,
         0.5f,  0.5f,  0.5f,  0.0f,  0.0f,  1.0f,  1.0f, 1.0f,
         0.5f,  0.5f,  0.5f,  0.0f,  0.0f,  1.0f,  1.0f, 1.0f,
        -0.5f,  0.5f,  0.5f,  0.0f,  0.0f,  1.0f,  0.0f, 1.0f,
        -0.5f, -0.5f,  0.5f,  0.0f,  0.0f,  1.0f,  0.0f, 0.0f,
        
        // Left face
        -0.5f,  0.5f,  0.5f, -1.0f,  0.0f,  0.0f,  1.0f, 0.0f,
        -0.5f,  0.5f, -0.5f, -1.0f,  0.0f,  0.0f,  1.0f, 1.0f,
        -0.5f, -0.5f, -0.5f, -1.0f,  0.0f,  0.0f,  0.0f, 1.0f,
        -0.5f, -0.5f, -0.5f, -1.0f,  0.0f,  0.0f,  0.0f, 1.0f,
        -0.5f, -0.5f,  0.5f, -1.0f,  0.0f,  0.0f,  0.0f, 0.0f,
        -0.5f,  0.5f,  0.5f, -1.0f,  0.0f,  0.0f,  1.0f, 0.0f,
        
        // Right face
         0.5f,  0.5f,  0.5f,  1.0f,  0.0f,  0.0f,  1.0f, 0.0f,
         0.5f, -0.5f, -0.5f,  1.0f,  0.0f,  0.0f,  0.0f, 1.0f,
         0.5f,  0.5f, -0.5f,  1.0f,  0.0f,  0.0f,  1.0f, 1.0f,
         0.5f, -0.5f, -0.5f,  1.0f,  0.0f,  0.0f,  0.0f, 1.0f,
         0.5f,  0.5f,  0.5f,  1.0f,  0.0f,  0.0f,  1.0f, 0.0f,
         0.5f, -0.5f,  0.5f,  1.0f,  0.0f,  0.0f,  0.0f, 0.0f,
        
        // Bottom face
        -0.5f, -0.5f, -0.5f,  0.0f, -1.0f,  0.0f,  0.0f, 1.0f,
         0.5f, -0.5f, -0.5f,  0.0f, -1.0f,  0.0f,  1.0f, 1.0f,
         0.5f, -0.5f,  0.5f,  0.0f, -1.0f,  0.0f,  1.0f, 0.0f,
         0.5f, -0.5f,  0.5f,  0.0f, -1.0f,  0.0f,  1.0f, 0.0f,
        -0.5f, -0.5f,  0.5f,  0.0f, -1.0f,  0.0f,  0.0f, 0.0f,
        -0.5f, -0.5f, -0.5f,  0.0f, -1.0f,  0.0f,  0.0f, 1.0f,
        
        // Top face
        -0.5f,  0.5f, -0.5f,  0.0f,  1.0f,  0.0f,  0.0f, 1.0f,
         0.5f,  0.5f,  0.5f,  0.0f,  1.0f,  0.0f,  1.0f, 0.0f,
         0.5f,  0.5f, -0.5f,  0.0f,  1.0f,  0.0f,  1.0f, 1.0f,
         0.5f,  0.5f,  0.5f,  0.0f,  1.0f,  0.0f,  1.0f, 0.0f,
        -0.5f,  0.5f, -0.5f,  0.0f,  1.0f,  0.0f,  0.0f, 1.0f,
        -0.5f,  0.5f,  0.5f,  0.0f,  1.0f,  0.0f,  0.0f, 0.0f
    };
    
    glGenVertexArrays(1, &cubeVAO);
    glGenBuffers(1, &cubeVBO);
    
    glBindVertexArray(cubeVAO);
    glBindBuffer(GL_ARRAY_BUFFER, cubeVBO);
    glBufferData(GL_ARRAY_BUFFER, sizeof(vertices), vertices, GL_STATIC_DRAW);
    
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 8 * sizeof(float), (void*)0);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 8 * sizeof(float), (void*)(3 * sizeof(float)));
    glEnableVertexAttribArray(1);
    glVertexAttribPointer(2, 2, GL_FLOAT, GL_FALSE, 8 * sizeof(float), (void*)(6 * sizeof(float)));
    glEnableVertexAttribArray(2);
    
    glBindVertexArray(0);
}

void setupCylinder(int segments)
{
    std::vector<float> vertices;
    std::vector<unsigned int> indices;
    
    float radius = 0.5f;
    float height = 1.0f;
    
    // Generate vertices for top and bottom circles
    for (int i = 0; i <= segments; i++) {
        float angle = 2.0f * 3.14159f * i / segments;
        float x = radius * cos(angle);
        float z = radius * sin(angle);
        
        // Bottom vertex
        vertices.push_back(x);
        vertices.push_back(-height / 2.0f);
        vertices.push_back(z);
        // Normal pointing outward
        vertices.push_back(cos(angle));
        vertices.push_back(0.0f);
        vertices.push_back(sin(angle));
        // Tex coords
        vertices.push_back((float)i / segments);
        vertices.push_back(0.0f);
        
        // Top vertex
        vertices.push_back(x);
        vertices.push_back(height / 2.0f);
        vertices.push_back(z);
        // Normal pointing outward
        vertices.push_back(cos(angle));
        vertices.push_back(0.0f);
        vertices.push_back(sin(angle));
        // Tex coords
        vertices.push_back((float)i / segments);
        vertices.push_back(1.0f);
    }
    
    // Center of bottom cap
    int bottomCenterIdx = static_cast<int>(vertices.size() / 8);
    vertices.push_back(0.0f);
    vertices.push_back(-height / 2.0f);
    vertices.push_back(0.0f);
    vertices.push_back(0.0f);
    vertices.push_back(-1.0f);
    vertices.push_back(0.0f);
    vertices.push_back(0.5f);
    vertices.push_back(0.5f);
    
    // Center of top cap
    int topCenterIdx = static_cast<int>(vertices.size() / 8);
    vertices.push_back(0.0f);
    vertices.push_back(height / 2.0f);
    vertices.push_back(0.0f);
    vertices.push_back(0.0f);
    vertices.push_back(1.0f);
    vertices.push_back(0.0f);
    vertices.push_back(0.5f);
    vertices.push_back(0.5f);
    
    // Bottom cap vertices
    int bottomCapStart = static_cast<int>(vertices.size() / 8);
    for (int i = 0; i <= segments; i++) {
        float angle = 2.0f * 3.14159f * i / segments;
        float x = radius * cos(angle);
        float z = radius * sin(angle);
        vertices.push_back(x);
        vertices.push_back(-height / 2.0f);
        vertices.push_back(z);
        vertices.push_back(0.0f);
        vertices.push_back(-1.0f);
        vertices.push_back(0.0f);
        vertices.push_back(0.5f + 0.5f * cos(angle));
        vertices.push_back(0.5f + 0.5f * sin(angle));
    }
    
    // Top cap vertices
    int topCapStart = static_cast<int>(vertices.size() / 8);
    for (int i = 0; i <= segments; i++) {
        float angle = 2.0f * 3.14159f * i / segments;
        float x = radius * cos(angle);
        float z = radius * sin(angle);
        vertices.push_back(x);
        vertices.push_back(height / 2.0f);
        vertices.push_back(z);
        vertices.push_back(0.0f);
        vertices.push_back(1.0f);
        vertices.push_back(0.0f);
        vertices.push_back(0.5f + 0.5f * cos(angle));
        vertices.push_back(0.5f + 0.5f * sin(angle));
    }
    
    // Side indices
    for (int i = 0; i < segments; i++) {
        int bottom = i * 2;
        int top = bottom + 1;
        int nextBottom = (i + 1) * 2;
        int nextTop = nextBottom + 1;
        
        indices.push_back(bottom);
        indices.push_back(top);
        indices.push_back(nextBottom);

        indices.push_back(top);
        indices.push_back(nextTop);
        indices.push_back(nextBottom);
    }
    
    // Bottom cap indices
    for (int i = 0; i < segments; i++) {
        indices.push_back(bottomCenterIdx);
        indices.push_back(bottomCapStart + i);
        indices.push_back(bottomCapStart + i + 1);
    }
    
    cylinderOpenIndexCount = static_cast<int>(indices.size());

    // Top cap indices
    for (int i = 0; i < segments; i++) {
        indices.push_back(topCenterIdx);
        indices.push_back(topCapStart + i + 1);
        indices.push_back(topCapStart + i);
    }

    cylinderIndexCount = static_cast<int>(indices.size());
    
    glGenVertexArrays(1, &cylinderVAO);
    glGenBuffers(1, &cylinderVBO);
    glGenBuffers(1, &cylinderEBO);
    
    glBindVertexArray(cylinderVAO);
    
    glBindBuffer(GL_ARRAY_BUFFER, cylinderVBO);
    glBufferData(GL_ARRAY_BUFFER, vertices.size() * sizeof(float), vertices.data(), GL_STATIC_DRAW);
    
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, cylinderEBO);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, indices.size() * sizeof(unsigned int), indices.data(), GL_STATIC_DRAW);
    
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 8 * sizeof(float), (void*)0);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 8 * sizeof(float), (void*)(3 * sizeof(float)));
    glEnableVertexAttribArray(1);
    glVertexAttribPointer(2, 2, GL_FLOAT, GL_FALSE, 8 * sizeof(float), (void*)(6 * sizeof(float)));
    glEnableVertexAttribArray(2);
    
    glBindVertexArray(0);
}

void setupSphere(int sectors, int stacks)
{
    std::vector<float> vertices;
    std::vector<unsigned int> indices;
    
    float radius = 1.0f;
    float PI = 3.14159265359f;
    
    for (int i = 0; i <= stacks; i++) {
        float stackAngle = PI / 2.0f - i * PI / stacks;
        float xy = radius * cos(stackAngle);
        float z = radius * sin(stackAngle);
        
        for (int j = 0; j <= sectors; j++) {
            float sectorAngle = j * 2.0f * PI / sectors;
            
            float x = xy * cos(sectorAngle);
            float y = xy * sin(sectorAngle);
            
            // Position
            vertices.push_back(x);
            vertices.push_back(y);
            vertices.push_back(z);

            // Normal
            vertices.push_back(x / radius);
            vertices.push_back(y / radius);
            vertices.push_back(z / radius);
            
            // Tex coords
            vertices.push_back((float)j / sectors);
            vertices.push_back((float)i / stacks);
        }
    }
    
    for (int i = 0; i < stacks; i++) {
        int k1 = i * (sectors + 1);
        int k2 = k1 + sectors + 1;
        
        for (int j = 0; j < sectors; j++, k1++, k2++) {
            if (i != 0) {
                indices.push_back(k1);
                indices.push_back(k2);
                indices.push_back(k1 + 1);
            }
            
            if (i != (stacks - 1)) {
                indices.push_back(k1 + 1);
                indices.push_back(k2);
                indices.push_back(k2 + 1);
            }
        }
    }
    
    sphereIndexCount = static_cast<int>(indices.size());
    
    glGenVertexArrays(1, &sphereVAO);
    glGenBuffers(1, &sphereVBO);
    glGenBuffers(1, &sphereEBO);
    
    glBindVertexArray(sphereVAO);
    
    glBindBuffer(GL_ARRAY_BUFFER, sphereVBO);
    glBufferData(GL_ARRAY_BUFFER, vertices.size() * sizeof(float), vertices.data(), GL_STATIC_DRAW);
    
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, sphereEBO);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, indices.size() * sizeof(unsigned int), indices.data(), GL_STATIC_DRAW);
    
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 8 * sizeof(float), (void*)0);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 8 * sizeof(float), (void*)(3 * sizeof(float)));
    glEnableVertexAttribArray(1);
    glVertexAttribPointer(2, 2, GL_FLOAT, GL_FALSE, 8 * sizeof(float), (void*)(6 * sizeof(float)));
    glEnableVertexAttribArray(2);
    
    glBindVertexArray(0);
}

void setupUI()
{
    // UI quad in bottom-right corner
    float uiVertices[] = {
        // positions        // tex coords
        0.6f, -0.95f,       0.0f, 0.0f,
        0.95f, -0.95f,      1.0f, 0.0f,
        0.95f, -0.75f,      1.0f, 1.0f,
        
        0.6f, -0.95f,       0.0f, 0.0f,
        0.95f, -0.75f,      1.0f, 1.0f,
        0.6f, -0.75f,       0.0f, 1.0f
    };
    
    glGenVertexArrays(1, &uiVAO);
    glGenBuffers(1, &uiVBO);
    
    glBindVertexArray(uiVAO);
    glBindBuffer(GL_ARRAY_BUFFER, uiVBO);
    glBufferData(GL_ARRAY_BUFFER, sizeof(uiVertices), uiVertices, GL_STATIC_DRAW);
    
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 4 * sizeof(float), (void*)0);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, 4 * sizeof(float), (void*)(2 * sizeof(float)));
    glEnableVertexAttribArray(1);
    
    glBindVertexArray(0);
}

void setupCrosshair()
{
    // Crosshair lines centered at screen (0,0)
    float size = 0.02f;
    float thickness = 0.003f;
    float gap = 0.008f;
    
    float crosshairVertices[] = {
        // Horizontal left line
        -size, -thickness,    0.0f, 0.0f,
        -gap, -thickness,     0.0f, 0.0f,
        -gap, thickness,      0.0f, 0.0f,
        -size, -thickness,    0.0f, 0.0f,
        -gap, thickness,      0.0f, 0.0f,
        -size, thickness,     0.0f, 0.0f,
        
        // Horizontal right line
        gap, -thickness,      0.0f, 0.0f,
        size, -thickness,     0.0f, 0.0f,
        size, thickness,      0.0f, 0.0f,
        gap, -thickness,      0.0f, 0.0f,
        size, thickness,      0.0f, 0.0f,
        gap, thickness,       0.0f, 0.0f,
        
        // Vertical top line
        -thickness, gap,      0.0f, 0.0f,
        thickness, gap,       0.0f, 0.0f,
        thickness, size,      0.0f, 0.0f,
        -thickness, gap,      0.0f, 0.0f,
        thickness, size,      0.0f, 0.0f,
        -thickness, size,     0.0f, 0.0f,
        
        // Vertical bottom line
        -thickness, -size,    0.0f, 0.0f,
        thickness, -size,     0.0f, 0.0f,
        thickness, -gap,      0.0f, 0.0f,
        -thickness, -size,    0.0f, 0.0f,
        thickness, -gap,      0.0f, 0.0f,
        -thickness, -gap,     0.0f, 0.0f,
    };
    
    glGenVertexArrays(1, &crosshairVAO);
    glGenBuffers(1, &crosshairVBO);
    
    glBindVertexArray(crosshairVAO);
    glBindBuffer(GL_ARRAY_BUFFER, crosshairVBO);
    glBufferData(GL_ARRAY_BUFFER, sizeof(crosshairVertices), crosshairVertices, GL_STATIC_DRAW);
    
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 4 * sizeof(float), (void*)0);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, 4 * sizeof(float), (void*)(2 * sizeof(float)));
    glEnableVertexAttribArray(1);
    
    glBindVertexArray(0);
}

void renderCrosshair(GLuint shader)
{
    glUseProgram(shader);
    
    // Use a 1x1 white texture or set useColor uniform
    glUniform1i(glGetUniformLocation(shader, "useColor"), 1);
    glUniform3f(glGetUniformLocation(shader, "solidColor"), 1.0f, 1.0f, 1.0f);
    glUniform1f(glGetUniformLocation(shader, "transparency"), 0.8f);
    
    glBindVertexArray(crosshairVAO);
    glDrawArrays(GL_TRIANGLES, 0, 24);
    glBindVertexArray(0);
    
    // Reset to texture mode
    glUniform1i(glGetUniformLocation(shader, "useColor"), 0);
}

GLuint createStudentInfoTexture()
{
    // Load student info image
    int width, height, channels;
    stbi_set_flip_vertically_on_load(true);
    unsigned char* data = stbi_load("ime.png", &width, &height, &channels, 4);
    
    if (!data) {
        std::cerr << "Failed to load ime.png" << std::endl;
        // Create fallback texture
        width = 256;
        height = 64;
        data = new unsigned char[width * height * 4];
        for (int i = 0; i < width * height * 4; i += 4) {
            data[i] = 50;
            data[i + 1] = 50;
            data[i + 2] = 80;
            data[i + 3] = 180;
        }
    }
    
    GLuint texture;
    glGenTextures(1, &texture);
    glBindTexture(GL_TEXTURE_2D, texture);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, width, height, 0, GL_RGBA, GL_UNSIGNED_BYTE, data);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    
    stbi_image_free(data);
    
    return texture;
}

void setShaderMaterial(GLuint shader, glm::vec3 color, float alpha, bool isEmissive, glm::vec3 emission)
{
    glUniform3fv(glGetUniformLocation(shader, "objectColor"), 1, glm::value_ptr(color));
    glUniform1f(glGetUniformLocation(shader, "alpha"), alpha);
    glUniform1i(glGetUniformLocation(shader, "isEmissive"), isEmissive);
    glUniform3fv(glGetUniformLocation(shader, "emissionColor"), 1, glm::value_ptr(emission));
    glUniform1i(glGetUniformLocation(shader, "useTexture"), false);
}

void renderScene(GLuint shader, float deltaTime)
{
    glUseProgram(shader);
    
    // Setup matrices
    glm::mat4 projection = glm::perspective(glm::radians(45.0f), 
                                            (float)SCREEN_WIDTH / (float)SCREEN_HEIGHT, 
                                            0.1f, 100.0f);
    glm::mat4 view = glm::lookAt(cameraPos, cameraPos + cameraFront, cameraUp);
    
    glUniformMatrix4fv(glGetUniformLocation(shader, "projection"), 1, GL_FALSE, glm::value_ptr(projection));
    glUniformMatrix4fv(glGetUniformLocation(shader, "view"), 1, GL_FALSE, glm::value_ptr(view));
    
    // Setup lighting
    glm::vec3 lightPos = glm::vec3(2.0f, 4.0f, 2.0f);
    glm::vec3 lightColor = glm::vec3(1.0f, 0.95f, 0.8f);
    
    glUniform3fv(glGetUniformLocation(shader, "lightPos"), 1, glm::value_ptr(lightPos));
    glUniform3fv(glGetUniformLocation(shader, "lightColor"), 1, glm::value_ptr(lightColor));
    glUniform1f(glGetUniformLocation(shader, "ambientStrength"), 0.3f);
    glUniform1f(glGetUniformLocation(shader, "diffuseStrength"), 0.7f);
    glUniform1f(glGetUniformLocation(shader, "specularStrength"), 0.5f);
    glUniform1f(glGetUniformLocation(shader, "shininess"), 32.0f);
    glUniform3fv(glGetUniformLocation(shader, "viewPos"), 1, glm::value_ptr(cameraPos));
    
    // Lamp light
    glUniform1i(glGetUniformLocation(shader, "lampOn"), acOn);
    glUniform3fv(glGetUniformLocation(shader, "lampPos"), 1, glm::value_ptr(lampPosition));
    glUniform3fv(glGetUniformLocation(shader, "lampColor"), 1, glm::value_ptr(glm::vec3(1.0f, 0.2f, 0.2f)));
    
    // Render floor
    glm::mat4 model = glm::mat4(1.0f);
    model = glm::translate(model, glm::vec3(0.0f, -0.5f, 0.0f));
    model = glm::scale(model, glm::vec3(20.0f, 0.1f, 20.0f));
    glUniformMatrix4fv(glGetUniformLocation(shader, "model"), 1, GL_FALSE, glm::value_ptr(model));
    setShaderMaterial(shader, glm::vec3(0.3f, 0.3f, 0.35f), 1.0f);
    glBindVertexArray(cubeVAO);
    glDrawArrays(GL_TRIANGLES, 0, 36);
    
    // Render wall
    model = glm::mat4(1.0f);
    model = glm::translate(model, glm::vec3(0.0f, 2.5f, -5.0f));
    model = glm::scale(model, glm::vec3(15.0f, 6.0f, 0.2f));
    glUniformMatrix4fv(glGetUniformLocation(shader, "model"), 1, GL_FALSE, glm::value_ptr(model));
    setShaderMaterial(shader, glm::vec3(0.8f, 0.8f, 0.75f), 1.0f);
    glDrawArrays(GL_TRIANGLES, 0, 36);
    
    // Render objects
    renderAC(shader);
    renderToilet(shader, toiletPosition);
    renderToilet(shader, toilet2Position, -1.0f);
    renderBasin(shader);
    renderDroplets(shader);
    
    // Render remote control in front of camera (if not holding basin)
    if (!holdingBasin) {
        renderRemote(shader);
    }
}

void renderCube(GLuint shader, glm::vec3 position, glm::vec3 scale, glm::vec3 color, float alpha)
{
    glm::mat4 model = glm::mat4(1.0f);
    model = glm::translate(model, position);
    model = glm::scale(model, scale);
    glUniformMatrix4fv(glGetUniformLocation(shader, "model"), 1, GL_FALSE, glm::value_ptr(model));
    setShaderMaterial(shader, color, alpha);
    
    glBindVertexArray(cubeVAO);
    glDrawArrays(GL_TRIANGLES, 0, 36);
}

void renderCylinder(GLuint shader, glm::vec3 position, glm::vec3 scale, glm::vec3 color, float alpha, bool openTop)
{
    glm::mat4 model = glm::mat4(1.0f);
    model = glm::translate(model, position);
    model = glm::scale(model, scale);
    glUniformMatrix4fv(glGetUniformLocation(shader, "model"), 1, GL_FALSE, glm::value_ptr(model));
    setShaderMaterial(shader, color, alpha);

    glBindVertexArray(cylinderVAO);
    glDrawElements(GL_TRIANGLES, openTop ? cylinderOpenIndexCount : cylinderIndexCount, GL_UNSIGNED_INT, 0);
}

void renderSphere(GLuint shader, glm::vec3 position, float radius, glm::vec3 color, float alpha)
{
    glm::mat4 model = glm::mat4(1.0f);
    model = glm::translate(model, position);
    model = glm::scale(model, glm::vec3(radius));
    glUniformMatrix4fv(glGetUniformLocation(shader, "model"), 1, GL_FALSE, glm::value_ptr(model));
    setShaderMaterial(shader, color, alpha);
    
    glBindVertexArray(sphereVAO);
    glDrawElements(GL_TRIANGLES, sphereIndexCount, GL_UNSIGNED_INT, 0);
}

void renderAC(GLuint shader)
{
    // AC main body (cuboid)
    glm::vec3 acColor = glm::vec3(0.9f, 0.9f, 0.92f);
    renderCube(shader, acPosition, glm::vec3(1.5f, 0.5f, 0.4f), acColor);
    
    // AC front panel
    renderCube(shader, acPosition + glm::vec3(0.0f, -0.1f, 0.21f), glm::vec3(1.4f, 0.3f, 0.02f), glm::vec3(0.85f, 0.85f, 0.88f));

    // Temperature screens
    renderScreens(shader);

    // Vents
    for (int i = 0; i < 5; i++) {
        float offset = -0.5f + i * 0.25f;
        renderCube(shader, acPosition + glm::vec3(offset, -0.1f, 0.23f), glm::vec3(0.15f, 0.02f, 0.02f), glm::vec3(0.2f, 0.2f, 0.25f));
    }
    
    // Lid (opens from bottom when AC is on)
    glm::mat4 lidModel = glm::mat4(1.0f);
    lidModel = glm::translate(lidModel, acPosition + glm::vec3(0.0f, -0.25f, 0.2f));
    lidModel = glm::rotate(lidModel, glm::radians(lidAngle), glm::vec3(1.0f, 0.0f, 0.0f));
    lidModel = glm::translate(lidModel, glm::vec3(0.0f, 0.0f, -0.1f));
    lidModel = glm::scale(lidModel, glm::vec3(1.4f, 0.05f, 0.2f));
    glUniformMatrix4fv(glGetUniformLocation(shader, "model"), 1, GL_FALSE, glm::value_ptr(lidModel));
    setShaderMaterial(shader, acColor, 1.0f);
    glBindVertexArray(cubeVAO);
    glDrawArrays(GL_TRIANGLES, 0, 36);
    
    // Lamp (indicator light)
    glm::vec3 lampColor = acOn ? glm::vec3(1.0f, 0.1f, 0.1f) : glm::vec3(0.3f, 0.1f, 0.1f);
    bool lampEmissive = acOn;
    
    glm::mat4 lampModel = glm::mat4(1.0f);
    lampModel = glm::translate(lampModel, lampPosition);
    lampModel = glm::scale(lampModel, glm::vec3(0.05f));
    glUniformMatrix4fv(glGetUniformLocation(shader, "model"), 1, GL_FALSE, glm::value_ptr(lampModel));
    setShaderMaterial(shader, lampColor, 1.0f, lampEmissive, lampColor);
    glBindVertexArray(sphereVAO);
    glDrawElements(GL_TRIANGLES, sphereIndexCount, GL_UNSIGNED_INT, 0);
}

void renderScreenCube(GLuint shader, glm::vec3 position, glm::vec3 scale, glm::vec3 color)
{
    glm::mat4 model = glm::mat4(1.0f);
    model = glm::translate(model, position);
    model = glm::scale(model, scale);
    glUniformMatrix4fv(glGetUniformLocation(shader, "model"), 1, GL_FALSE, glm::value_ptr(model));
    setShaderMaterial(shader, color, 1.0f, true, color);
    glBindVertexArray(cubeVAO);
    glDrawArrays(GL_TRIANGLES, 0, 36);
}

void renderDigit3D(GLuint shader, int digit, glm::vec3 pos, float scale, glm::vec3 color)
{
    if (digit < 0 || digit > 9) return;

    bool segs[10][7] = {
        {1,1,1,0,1,1,1}, // 0
        {0,0,1,0,0,1,0}, // 1
        {1,0,1,1,1,0,1}, // 2
        {1,0,1,1,0,1,1}, // 3
        {0,1,1,1,0,1,0}, // 4
        {1,1,0,1,0,1,1}, // 5
        {1,1,0,1,1,1,1}, // 6
        {1,0,1,0,0,1,0}, // 7
        {1,1,1,1,1,1,1}, // 8
        {1,1,1,1,0,1,1}, // 9
    };

    float segLen = 0.032f * scale;
    float segThick = 0.007f * scale;
    float vSpace = 0.022f * scale;
    float hOffset = 0.015f * scale;
    float depth = 0.005f;

    // 0: top horizontal
    if (segs[digit][0])
        renderScreenCube(shader, pos + glm::vec3(0, vSpace, 0), glm::vec3(segLen, segThick, depth), color);
    // 1: top-left vertical
    if (segs[digit][1])
        renderScreenCube(shader, pos + glm::vec3(-hOffset, vSpace * 0.5f, 0), glm::vec3(segThick, segLen * 0.7f, depth), color);
    // 2: top-right vertical
    if (segs[digit][2])
        renderScreenCube(shader, pos + glm::vec3(hOffset, vSpace * 0.5f, 0), glm::vec3(segThick, segLen * 0.7f, depth), color);
    // 3: middle horizontal
    if (segs[digit][3])
        renderScreenCube(shader, pos, glm::vec3(segLen, segThick, depth), color);
    // 4: bottom-left vertical
    if (segs[digit][4])
        renderScreenCube(shader, pos + glm::vec3(-hOffset, -vSpace * 0.5f, 0), glm::vec3(segThick, segLen * 0.7f, depth), color);
    // 5: bottom-right vertical
    if (segs[digit][5])
        renderScreenCube(shader, pos + glm::vec3(hOffset, -vSpace * 0.5f, 0), glm::vec3(segThick, segLen * 0.7f, depth), color);
    // 6: bottom horizontal
    if (segs[digit][6])
        renderScreenCube(shader, pos + glm::vec3(0, -vSpace, 0), glm::vec3(segLen, segThick, depth), color);
}

void renderTemperature3D(GLuint shader, int temp, glm::vec3 pos, float scale, glm::vec3 color)
{
    float digitSpacing = 0.045f * scale;
    float depth = 0.005f;

    bool negative = temp < 0;
    if (negative) temp = -temp;

    // Minus sign
    if (negative) {
        renderScreenCube(shader, pos + glm::vec3(-digitSpacing * 1.3f, 0, 0),
                         glm::vec3(0.022f * scale, 0.005f * scale, depth), color);
    }

    // Digits
    if (temp >= 10) {
        renderDigit3D(shader, temp / 10, pos + glm::vec3(-digitSpacing * 0.4f, 0, 0), scale, color);
        renderDigit3D(shader, temp % 10, pos + glm::vec3(digitSpacing * 0.4f, 0, 0), scale, color);
    } else {
        renderDigit3D(shader, temp, pos, scale, color);
    }

    // Degree symbol (small square)
    float cX = digitSpacing * 1.1f;
    renderScreenCube(shader, pos + glm::vec3(cX, 0.018f * scale, 0),
                     glm::vec3(0.005f * scale, 0.005f * scale, depth), color);
    // C letter
    renderScreenCube(shader, pos + glm::vec3(cX + 0.013f * scale, 0.012f * scale, 0),
                     glm::vec3(0.016f * scale, 0.004f * scale, depth), color);
    renderScreenCube(shader, pos + glm::vec3(cX + 0.005f * scale, 0.0f, 0),
                     glm::vec3(0.004f * scale, 0.028f * scale, depth), color);
    renderScreenCube(shader, pos + glm::vec3(cX + 0.013f * scale, -0.012f * scale, 0),
                     glm::vec3(0.016f * scale, 0.004f * scale, depth), color);
}

void renderStatusIcon(GLuint shader, glm::vec3 pos, float scale, int desiredT, int measuredT)
{
    float depth = 0.005f;

    if (desiredT > measuredT) {
        // Fire icon - stacked rectangles (red, orange, yellow)
        renderScreenCube(shader, pos + glm::vec3(0, -0.01f * scale, 0),
                         glm::vec3(0.025f * scale, 0.025f * scale, depth), glm::vec3(1.0f, 0.2f, 0.0f));
        renderScreenCube(shader, pos,
                         glm::vec3(0.018f * scale, 0.018f * scale, depth), glm::vec3(1.0f, 0.6f, 0.0f));
        renderScreenCube(shader, pos + glm::vec3(0, 0.01f * scale, 0),
                         glm::vec3(0.01f * scale, 0.01f * scale, depth), glm::vec3(1.0f, 1.0f, 0.0f));
    } else if (desiredT < measuredT) {
        // Snowflake icon - cross pattern
        float size = 0.028f * scale;
        float thick = 0.005f * scale;
        glm::vec3 snowColor = glm::vec3(0.6f, 0.85f, 1.0f);
        renderScreenCube(shader, pos, glm::vec3(thick, size, depth), snowColor);
        renderScreenCube(shader, pos, glm::vec3(size, thick, depth), snowColor);
        // Diagonal arms
        float arm = size * 0.35f;
        renderScreenCube(shader, pos + glm::vec3(arm, arm, 0), glm::vec3(arm, thick, depth), snowColor);
        renderScreenCube(shader, pos + glm::vec3(-arm, -arm, 0), glm::vec3(arm, thick, depth), snowColor);
        renderScreenCube(shader, pos + glm::vec3(-arm, arm, 0), glm::vec3(arm, thick, depth), snowColor);
        renderScreenCube(shader, pos + glm::vec3(arm, -arm, 0), glm::vec3(arm, thick, depth), snowColor);
    } else {
        // Checkmark icon
        glm::vec3 checkColor = glm::vec3(0.2f, 1.0f, 0.2f);
        renderScreenCube(shader, pos + glm::vec3(-0.008f * scale, -0.005f * scale, 0),
                         glm::vec3(0.005f * scale, 0.018f * scale, depth), checkColor);
        renderScreenCube(shader, pos + glm::vec3(0.008f * scale, 0.005f * scale, 0),
                         glm::vec3(0.005f * scale, 0.028f * scale, depth), checkColor);
    }
}

void renderScreens(GLuint shader)
{
    glm::vec3 screenBase = acPosition + glm::vec3(0.0f, 0.05f, 0.22f);
    float spacing = 0.28f;
    glm::vec3 screenSize = glm::vec3(0.18f, 0.1f, 0.02f);
    float digitZ = 0.012f;

    // Screen backgrounds (always dark)
    glm::vec3 screenColor = glm::vec3(0.05f, 0.05f, 0.05f);
    renderCube(shader, screenBase + glm::vec3(-spacing, 0, 0), screenSize, screenColor);
    renderCube(shader, screenBase, screenSize, screenColor);
    renderCube(shader, screenBase + glm::vec3(spacing, 0, 0), screenSize, screenColor);

    if (acOn) {
        float scale = 1.0f;

        // Screen 1: Desired temperature (green)
        glm::vec3 s1 = screenBase + glm::vec3(-spacing, 0, digitZ);
        renderTemperature3D(shader, desiredTemp, s1, scale, glm::vec3(0.0f, 1.0f, 0.0f));

        // Screen 2: Measured temperature (cyan)
        glm::vec3 s2 = screenBase + glm::vec3(0, 0, digitZ);
        renderTemperature3D(shader, (int)round(measuredTemp), s2, scale, glm::vec3(0.0f, 1.0f, 1.0f));

        // Screen 3: Status icon (fire/snowflake/checkmark)
        glm::vec3 s3 = screenBase + glm::vec3(spacing, 0, digitZ);
        renderStatusIcon(shader, s3, scale, desiredTemp, (int)round(measuredTemp));
    }
}

void renderBasin(GLuint shader)
{
    glm::vec3 basinRenderPos;
    
    if (holdingBasin) {
        // Position basin in front of camera
        basinRenderPos = cameraPos + cameraFront * 0.8f + glm::vec3(0.0f, -0.3f, 0.0f);
    } else {
        basinRenderPos = basinPosition;
    }
    
    // Basin (hollow cylinder - render both sides since it's open)
    glDisable(GL_CULL_FACE);
    glm::vec3 basinColor = glm::vec3(0.4f, 0.5f, 0.6f);
    renderCylinder(shader, basinRenderPos, glm::vec3(0.6f, 0.4f, 0.6f), basinColor, 1.0f, true);

    // Water inside basin
    if (basinWaterLevel > 0.01f && !basinEmptied) {
        float waterHeight = basinWaterLevel * 0.35f;
        glm::vec3 waterPos = basinRenderPos + glm::vec3(0.0f, -0.2f + waterHeight / 2.0f, 0.0f);

        // Enable blending for transparent water
        glEnable(GL_BLEND);
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);

        renderCylinder(shader, waterPos, glm::vec3(0.55f, waterHeight, 0.55f), glm::vec3(0.2f, 0.4f, 0.8f), 0.6f);
    }
    if (cullFaceEnabled) glEnable(GL_CULL_FACE);
}

void renderToilet(GLuint shader, glm::vec3 pos, float facing)
{
    glDisable(GL_CULL_FACE);

    glm::vec3 toiletColor = glm::vec3(0.95f, 0.95f, 0.97f);
    float f = facing;

    // Base
    renderCylinder(shader, pos + glm::vec3(0.0f, 0.15f, 0.0f), glm::vec3(0.5f, 0.3f, 0.5f), toiletColor);

    // Bowl (open top, no lid, no seat)
    renderCylinder(shader, pos + glm::vec3(0.0f, 0.45f, 0.1f * f), glm::vec3(0.45f, 0.3f, 0.5f), toiletColor, 1.0f, true);

    // Tank
    renderCube(shader, pos + glm::vec3(0.0f, 0.6f, -0.25f * f), glm::vec3(0.4f, 0.5f, 0.25f), toiletColor);

    // Water in bowl
    renderCylinder(shader, pos + glm::vec3(0.0f, 0.4f, 0.1f * f), glm::vec3(0.35f, 0.15f, 0.4f), glm::vec3(0.3f, 0.5f, 0.8f), 0.7f);

    // Flush handle
    renderCube(shader, pos + glm::vec3(0.22f, 0.75f, -0.25f * f), glm::vec3(0.08f, 0.04f, 0.15f), glm::vec3(0.7f, 0.7f, 0.75f));

    if (cullFaceEnabled) glEnable(GL_CULL_FACE);
}

void renderRemote(GLuint shader)
{
    // Position remote in front of camera (lower right)
    glm::vec3 remotePos = cameraPos + cameraFront * 0.4f;
    remotePos += glm::normalize(glm::cross(cameraFront, cameraUp)) * 0.15f;
    remotePos -= cameraUp * 0.1f;
    
    // Calculate rotation to face camera direction
    glm::mat4 model = glm::mat4(1.0f);
    model = glm::translate(model, remotePos);
    
    // Rotate to match camera orientation
    float remoteYaw = atan2(cameraFront.x, cameraFront.z);
    model = glm::rotate(model, remoteYaw, glm::vec3(0.0f, 1.0f, 0.0f));
    model = glm::rotate(model, glm::radians(pitch), glm::vec3(1.0f, 0.0f, 0.0f));
    model = glm::rotate(model, glm::radians(-20.0f), glm::vec3(1.0f, 0.0f, 0.0f));
    
    // Remote body
    glm::mat4 bodyModel = model;
    bodyModel = glm::scale(bodyModel, glm::vec3(0.04f, 0.12f, 0.015f));
    glUniformMatrix4fv(glGetUniformLocation(shader, "model"), 1, GL_FALSE, glm::value_ptr(bodyModel));
    setShaderMaterial(shader, glm::vec3(0.1f, 0.1f, 0.12f), 1.0f);
    glBindVertexArray(cubeVAO);
    glDrawArrays(GL_TRIANGLES, 0, 36);
    
    // Buttons
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 2; j++) {
            glm::mat4 buttonModel = model;
            buttonModel = glm::translate(buttonModel, glm::vec3(-0.008f + j * 0.016f, 0.02f - i * 0.025f, 0.008f));
            buttonModel = glm::scale(buttonModel, glm::vec3(0.012f, 0.012f, 0.004f));
            glUniformMatrix4fv(glGetUniformLocation(shader, "model"), 1, GL_FALSE, glm::value_ptr(buttonModel));
            setShaderMaterial(shader, glm::vec3(0.5f, 0.5f, 0.55f), 1.0f);
            glDrawArrays(GL_TRIANGLES, 0, 36);
        }
    }
    
    // Power button (red)
    glm::mat4 powerModel = model;
    powerModel = glm::translate(powerModel, glm::vec3(0.0f, 0.045f, 0.008f));
    powerModel = glm::scale(powerModel, glm::vec3(0.015f, 0.015f, 0.004f));
    glUniformMatrix4fv(glGetUniformLocation(shader, "model"), 1, GL_FALSE, glm::value_ptr(powerModel));
    setShaderMaterial(shader, glm::vec3(0.8f, 0.2f, 0.2f), 1.0f);
    glDrawArrays(GL_TRIANGLES, 0, 36);
    
    // Display
    glm::mat4 displayModel = model;
    displayModel = glm::translate(displayModel, glm::vec3(0.0f, -0.035f, 0.008f));
    displayModel = glm::scale(displayModel, glm::vec3(0.03f, 0.015f, 0.002f));
    glUniformMatrix4fv(glGetUniformLocation(shader, "model"), 1, GL_FALSE, glm::value_ptr(displayModel));
    setShaderMaterial(shader, glm::vec3(0.2f, 0.4f, 0.3f), 1.0f);
    glDrawArrays(GL_TRIANGLES, 0, 36);
}

void renderDroplets(GLuint shader)
{
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    
    for (const auto& droplet : droplets) {
        if (droplet.active) {
            renderSphere(shader, droplet.position, 0.03f, glm::vec3(0.2f, 0.5f, 0.9f), 0.7f);
        }
    }
}

void updateDroplets(float deltaTime)
{
    // Spawn new droplets
    dropletSpawnTimer += deltaTime;
    if (dropletSpawnTimer >= DROPLET_SPAWN_INTERVAL) {
        dropletSpawnTimer = 0.0f;
        
        // Find inactive droplet
        for (auto& droplet : droplets) {
            if (!droplet.active) {
                droplet.active = true;
                // Spawn from bottom of AC
                float xOffset = (rand() % 100 - 50) / 100.0f * 0.3f;
                droplet.position = acPosition + glm::vec3(xOffset, -0.3f, 0.3f);
                droplet.speed = 1.5f + (rand() % 100) / 100.0f * 0.5f;
                break;
            }
        }
    }
    
    // Update droplet positions
    float basinTop = basinPosition.y + 0.2f;
    float basinRadius = 0.25f;
    
    for (auto& droplet : droplets) {
        if (droplet.active) {
            droplet.position.y -= droplet.speed * deltaTime;
            
            // Check if droplet reached basin
            float dx = droplet.position.x - basinPosition.x;
            float dz = droplet.position.z - basinPosition.z;
            float dist = sqrt(dx * dx + dz * dz);
            
            if (droplet.position.y < basinTop && dist < basinRadius) {
                droplet.active = false;
                
                // Add water to basin
                if (!basinFull) {
                    basinWaterLevel += 0.02f;
                    if (basinWaterLevel >= BASIN_MAX_WATER) {
                        basinWaterLevel = BASIN_MAX_WATER;
                        basinFull = true;
                        acOn = false; // Auto turn off when full
                        // Clear all droplets
                        for (auto& d : droplets) {
                            d.active = false;
                        }
                        std::cout << "Basin is full! AC turned off automatically." << std::endl;
                    }
                }
            }
            
            // Remove droplets that fall below floor
            if (droplet.position.y < -0.5f) {
                droplet.active = false;
            }
        }
    }
}

void renderUI(GLuint shader)
{
    glUseProgram(shader);
    
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, studentInfoTexture);
    glUniform1i(glGetUniformLocation(shader, "uiTexture"), 0);
    glUniform1f(glGetUniformLocation(shader, "transparency"), 0.7f);
    
    glBindVertexArray(uiVAO);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glBindVertexArray(0);
}

bool isLookingAtLamp()
{
    // Ray-sphere intersection test
    glm::vec3 rayDir = cameraFront;
    glm::vec3 rayOrigin = cameraPos;
    glm::vec3 sphereCenter = lampPosition;
    float sphereRadius = 0.15f; // Larger hitbox for easier clicking
    
    glm::vec3 oc = rayOrigin - sphereCenter;
    float a = glm::dot(rayDir, rayDir);
    float b = 2.0f * glm::dot(oc, rayDir);
    float c = glm::dot(oc, oc) - sphereRadius * sphereRadius;
    float discriminant = b * b - 4 * a * c;
    
    if (discriminant > 0) {
        float t = (-b - sqrt(discriminant)) / (2.0f * a);
        if (t > 0) { // No distance limit
            return true;
        }
    }
    
    return false;
}

bool isLookingAtBasin()
{
    // Direction check only (no distance limit)
    glm::vec3 toBasin = basinPosition - cameraPos;
    
    glm::vec3 toBasinNorm = glm::normalize(toBasin);
    float dot = glm::dot(cameraFront, toBasinNorm);
    
    return dot > 0.9f; // Looking roughly at basin
}

float getAngleFromAC()
{
    // Calculate angle between camera forward direction and direction to AC
    glm::vec3 toAC = acPosition - cameraPos;
    toAC.y = 0; // Only consider horizontal plane
    toAC = glm::normalize(toAC);
    
    glm::vec3 camForward = cameraFront;
    camForward.y = 0;
    camForward = glm::normalize(camForward);
    
    float dot = glm::dot(camForward, toAC);
    float angle = acos(glm::clamp(dot, -1.0f, 1.0f));
    
    // Convert to degrees
    return glm::degrees(angle);
}
