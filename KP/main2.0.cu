%%writefile main.cu
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <vector>
#include <string>
#include <fstream>
#include <sstream>
#include <iostream>
#include <chrono>
#include <utility>
#include <cuda_runtime.h>


#ifdef __CUDACC__
    #define HD __host__ __device__
#else
    #define HD
#endif

#define MAX_DEPTH 16
#define MAX_TEX 1024

struct Vec3 {
    float x, y, z;
    HD Vec3() : x(0), y(0), z(0) {}
    HD Vec3(float x_, float y_, float z_) : x(x_), y(y_), z(z_) {}
    HD Vec3 operator+(const Vec3& o) const { return Vec3(x+o.x, y+o.y, z+o.z); }
    HD Vec3 operator-(const Vec3& o) const { return Vec3(x-o.x, y-o.y, z-o.z); }
    HD Vec3 operator*(float s) const { return Vec3(x*s, y*s, z*s); }
    HD Vec3 operator*(const Vec3& o) const { return Vec3(x*o.x, y*o.y, z*o.z); }
    HD Vec3 operator/(float s) const { return Vec3(x/s, y/s, z/s); }
    HD float dot(const Vec3& o) const { return x*o.x + y*o.y + z*o.z; }
    HD Vec3 cross(const Vec3& o) const {
        return Vec3(y*o.z - z*o.y, z*o.x - x*o.z, x*o.y - y*o.x);
    }
    HD Vec3 normalize() const {
        float len = sqrtf(x*x + y*y + z*z);
        return len > 0 ? Vec3(x/len, y/len, z/len) : Vec3();
    }
};

struct Ray { Vec3 origin, dir; };

struct FacePlane {
    Vec3 normal;
    float d;
};

struct Polyhedron {
    Vec3 center;
    float radius;
    Vec3 color;
    float reflectivity;
    float transparency;
    int type;
    FacePlane planes[20];
    int faceCount;
    Vec3 edgeLights[256];
    int lightCount;
};

struct CameraParams {
    float rc0, zc0, phic0;
    float Acr, Acz;
    float wcr, wcz, wcphi;
    float pcr, pcz, pcphi;
    float rn0, zn0, phin0;
    float Anr, Anz;
    float wnr, wnz, wnphi;
    float pnr, pnz, pnphi;
};

struct Floor {
    Vec3 pts[4];
    Vec3 normal;
    float d;
    Vec3 tint;
    float reflect;
    int texW, texH;
    std::vector<unsigned char> texData;
    bool hasTexture;
};

struct SceneConfig {
    int frameCount;
    std::string outputPath;
    int width, height;
    float fovDeg;
    CameraParams cam;
    Polyhedron bodies[3];
    Floor floor;
    Vec3 lights[4];
    Vec3 lightColors[4];
    int lightCount;
    int maxDepth;
    int sqrtSamples;
};

void initTetrahedron(Polyhedron& p, Vec3 center, float radius);
void initCube(Polyhedron& p, Vec3 center, float radius);
void initIcosahedron(Polyhedron& p, Vec3 center, float radius);
void addEdgeLights(Polyhedron& p, int lightsPerEdge);
SceneConfig parseInputFile(const std::string& path);
void printDefaultConfig();
bool loadTextureRaw(const std::string& path, Floor& floor, int assumedW);
Vec3 traceRayCPU(Ray ray, int depth, Polyhedron* polys, int polyCount,
                 Vec3* lights, int lightCount, Vec3 bg);


__global__ void renderKernel(Vec3* output, int width, int height,
                             Polyhedron* polys, int polyCount,
                             Vec3* lights, int lightCount,
                             CameraParams cam, float fovDeg,
                             int sqrtSamples, int maxDepth,
                             Vec3 floorNormal, float floorD,
                             Vec3 floorTint, int floorHasTex,
                             unsigned char* floorTex, int floorTexW, int floorTexH);


void initTetrahedron(Polyhedron& p, Vec3 center, float radius) {
    p.type = 0;
    p.center = center;
    p.radius = radius;
    p.faceCount = 4;
    Vec3 v[4] = {{1, 1, 1}, {1, -1, -1}, {-1, 1, -1}, {-1, -1, 1}};
    for (int i = 0; i < 4; ++i) {
        float len = sqrtf(v[i].dot(v[i]));
        v[i] = v[i] * (radius / len) + center;
    }
    int faceVertIdx[4][3] = {{1, 2, 3}, {0, 2, 3}, {0, 1, 3}, {0, 1, 2}};
    for (int f = 0; f < 4; ++f) {
        Vec3 a = v[faceVertIdx[f][0]];
        Vec3 b = v[faceVertIdx[f][1]];
        Vec3 c = v[faceVertIdx[f][2]];
        Vec3 n = (b - a).cross(c - a).normalize();
        if (n.dot(a - center) < 0) n = n * -1.0f;
        p.planes[f].normal = n;
        p.planes[f].d = n.dot(a);
    }
}

void initCube(Polyhedron& p, Vec3 center, float radius) {
    p.type = 1;
    p.center = center;
    p.radius = radius;
    p.faceCount = 6;
    float h = radius / sqrtf(3.0f);
    Vec3 normals[6] = {{1,0,0}, {-1,0,0}, {0,1,0}, {0,-1,0}, {0,0,1}, {0,0,-1}};
    for (int i = 0; i < 6; ++i) {
        p.planes[i].normal = normals[i];
        p.planes[i].d = normals[i].dot(center) + h;
    }
}

void initIcosahedron(Polyhedron& p, Vec3 center, float radius) {
    p.type = 2;
    p.center = center;
    p.radius = radius;
    p.faceCount = 20;
    float phi = (1.0f + sqrtf(5.0f)) / 2.0f;
    Vec3 verts[12] = {
        {-1, phi,0},{1, phi,0},{-1,-phi,0},{1,-phi,0},
        {0,-1, phi},{0,1, phi},{0,-1,-phi},{0,1,-phi},
        {phi,0,-1},{phi,0,1},{-phi,0,-1},{-phi,0,1}
    };
    for (int i = 0; i < 12; ++i) {
        float len = sqrtf(verts[i].dot(verts[i]));
        verts[i] = verts[i] * (radius / len) + center;
    }
    int faces[20][3] = {
        {0,11,5},{0,5,1},{0,1,7},{0,7,10},{0,10,11},
        {1,5,9},{5,11,4},{11,10,2},{10,7,6},{7,1,8},
        {3,9,4},{3,4,2},{3,2,6},{3,6,8},{3,8,9},
        {4,9,5},{2,4,11},{6,2,10},{8,6,7},{9,8,1}
    };
    for (int f = 0; f < 20; ++f) {
        Vec3 a = verts[faces[f][0]];
        Vec3 b = verts[faces[f][1]];
        Vec3 c = verts[faces[f][2]];
        Vec3 n = (b - a).cross(c - a).normalize();
        if (n.dot(a - center) < 0) n = n * -1.0f;
        p.planes[f].normal = n;
        p.planes[f].d = n.dot(a);
    }
}

void addEdgeLights(Polyhedron& p, int lightsPerEdge) {
    p.lightCount = 0;
    if (lightsPerEdge <= 0) return;
    std::vector<Vec3> verts;
    std::vector<std::pair<int,int>> edges;

    if (p.type == 0) {
        Vec3 v[4] = {{1,1,1},{1,-1,-1},{-1,1,-1},{-1,-1,1}};
        for (int i = 0; i < 4; ++i) {
            float len = sqrtf(v[i].dot(v[i]));
            verts.push_back(v[i] * (p.radius / len) + p.center);
        }
        int e[6][2] = {{0,1},{0,2},{0,3},{1,2},{1,3},{2,3}};
        for (auto& x : e) edges.push_back({x[0], x[1]});
    } else if (p.type == 1) {
        float h = p.radius / sqrtf(3.0f);
        Vec3 base[8] = {
            {-h,-h,-h},{h,-h,-h},{h,h,-h},{-h,h,-h},
            {-h,-h,h},{h,-h,h},{h,h,h},{-h,h,h}
        };
        for (int i = 0; i < 8; ++i) verts.push_back(base[i] + p.center);
        int e[12][2] = {
            {0,1},{1,2},{2,3},{3,0},{4,5},{5,6},{6,7},{7,4},{0,4},{1,5},{2,6},{3,7}
        };
        for (auto& x : e) edges.push_back({x[0], x[1]});
    } else {
        float phi = (1.0f + sqrtf(5.0f)) / 2.0f;
        Vec3 v[12] = {
            {-1, phi,0},{1, phi,0},{-1,-phi,0},{1,-phi,0},
            {0,-1, phi},{0,1, phi},{0,-1,-phi},{0,1,-phi},
            {phi,0,-1},{phi,0,1},{-phi,0,-1},{-phi,0,1}
        };
        for (int i = 0; i < 12; ++i) {
            float len = sqrtf(v[i].dot(v[i]));
            verts.push_back(v[i] * (p.radius / len) + p.center);
        }
        int e[30][2] = {
            {0,1},{0,5},{0,7},{0,10},{0,11},
            {1,5},{1,7},{1,8},{1,9},
            {2,3},{2,4},{2,6},{2,10},{2,11},
            {3,4},{3,6},{3,8},{3,9},
            {4,5},{4,9},{4,11},{5,9},{5,11},
            {6,7},{6,8},{6,10},{7,8},{7,10},{8,9},{9,11}
        };
        for (auto& x : e) edges.push_back({x[0], x[1]});
    }

    int totalSlots = (int)edges.size() * lightsPerEdge;
    if (totalSlots > 256) totalSlots = 256;
    int idx = 0;
    for (auto& e : edges) {
        if (idx >= totalSlots) break;
        for (int k = 0; k < lightsPerEdge && idx < totalSlots; ++k) {
            float t = (k + 0.5f) / lightsPerEdge;
            Vec3 pos = verts[e.first] * (1.0f - t) + verts[e.second] * t;
            p.edgeLights[idx++] = pos;
        }
    }
    p.lightCount = idx;
}


bool loadTextureRaw(const std::string& path, Floor& floor, int assumedW) {
    std::ifstream f(path, std::ios::binary);
    if (!f.is_open()) {
        std::cerr << "[TEX] Cannot open " << path << ", using checkerboard.\n";
        floor.hasTexture = false;
        return false;
    }
    f.seekg(0, std::ios::end);
    size_t size = f.tellg();
    f.seekg(0, std::ios::beg);

    if (size == 0 || size % 3 != 0) {
        std::cerr << "[TEX] Invalid size " << size << ", using checkerboard.\n";
        floor.hasTexture = false;
        return false;
    }
    int totalPixels = (int)(size / 3);
    int w = (int)sqrtf((float)totalPixels);
    int h = totalPixels / w;
    if (w * h != totalPixels) {
        w = assumedW;
        h = totalPixels / w;
    }
    if (w > MAX_TEX || h > MAX_TEX || w <= 0 || h <= 0) {
        std::cerr << "[TEX] Texture too large: " << w << "x" << h << "\n";
        floor.hasTexture = false;
        return false;
    }
    floor.texW = w;
    floor.texH = h;
    floor.texData.resize(size);
    f.read((char*)floor.texData.data(), size);
    f.close();
    floor.hasTexture = true;
    std::cerr << "[TEX] Loaded " << path << " as " << w << "x" << h << "\n";
    return true;
}


static bool readNonEmptyLine(std::ifstream& f, std::string& line) {
    while (std::getline(f, line)) {
        size_t a = line.find_first_not_of(" \t\r\n");
        if (a != std::string::npos) return true;
    }
    return false;
}

SceneConfig parseInputFile(const std::string& path) {
    SceneConfig cfg;
    std::ifstream f(path);
    if (!f.is_open()) { std::cerr << "Cannot open " << path << "\n"; std::exit(1); }
    std::string line;

    readNonEmptyLine(f, line);
    cfg.frameCount = std::stoi(line);
    readNonEmptyLine(f, cfg.outputPath);
    readNonEmptyLine(f, line);
    { std::istringstream ss(line); ss >> cfg.width >> cfg.height >> cfg.fovDeg; }

    readNonEmptyLine(f, line);
    { std::istringstream ss(line);
      ss >> cfg.cam.rc0 >> cfg.cam.zc0 >> cfg.cam.phic0
         >> cfg.cam.Acr >> cfg.cam.Acz
         >> cfg.cam.wcr >> cfg.cam.wcz >> cfg.cam.wcphi
         >> cfg.cam.pcr >> cfg.cam.pcz; }
    cfg.cam.pcphi = 0;

    readNonEmptyLine(f, line);
    { std::istringstream ss(line);
      ss >> cfg.cam.rn0 >> cfg.cam.zn0 >> cfg.cam.phin0
         >> cfg.cam.Anr >> cfg.cam.Anz
         >> cfg.cam.wnr >> cfg.cam.wnz >> cfg.cam.wnphi
         >> cfg.cam.pnr >> cfg.cam.pnz; }
    cfg.cam.pnphi = 0;

    for (int b = 0; b < 3; ++b) {
        readNonEmptyLine(f, line);
        std::istringstream ss(line);
        Polyhedron p;
        ss >> p.center.x >> p.center.y >> p.center.z
           >> p.color.x >> p.color.y >> p.color.z
           >> p.radius >> p.reflectivity >> p.transparency;
        int lightsPerEdge = 1;
        ss >> lightsPerEdge;
        p.type = b;
        if (b == 0)      initTetrahedron(p, p.center, p.radius);
        else if (b == 1) initCube(p, p.center, p.radius);
        else             initIcosahedron(p, p.center, p.radius);
        addEdgeLights(p, lightsPerEdge);
        cfg.bodies[b] = p;
    }

    readNonEmptyLine(f, line);
    {
        std::istringstream ss(line);
        for (int i = 0; i < 4; ++i) {
            ss >> cfg.floor.pts[i].x >> cfg.floor.pts[i].y >> cfg.floor.pts[i].z;
        }
        std::string texPath;
        ss >> texPath;
        ss >> cfg.floor.tint.x >> cfg.floor.tint.y >> cfg.floor.tint.z;
        ss >> cfg.floor.reflect;
        std::cerr << "[FLOOR] texPath='" << texPath << "'\n";
        Vec3 e1 = cfg.floor.pts[1] - cfg.floor.pts[0];
        Vec3 e2 = cfg.floor.pts[2] - cfg.floor.pts[0];
        cfg.floor.normal = e1.cross(e2).normalize();
        cfg.floor.d = cfg.floor.normal.dot(cfg.floor.pts[0]);
        cfg.floor.hasTexture = false;
        cfg.floor.texW = 0; cfg.floor.texH = 0;
        std::string expanded = texPath;
        if (expanded.size() > 0 && expanded[0] == '~') {
            const char* home = getenv("HOME");
            if (home) expanded = std::string(home) + expanded.substr(1);
        }
        loadTextureRaw(expanded, cfg.floor, 64);
    }

    readNonEmptyLine(f, line);
    cfg.lightCount = std::stoi(line);
    if (cfg.lightCount > 4) cfg.lightCount = 4;
    for (int i = 0; i < cfg.lightCount; ++i) {
        readNonEmptyLine(f, line);
        std::istringstream ss(line);
        ss >> cfg.lights[i].x >> cfg.lights[i].y >> cfg.lights[i].z
           >> cfg.lightColors[i].x >> cfg.lightColors[i].y >> cfg.lightColors[i].z;
    }

    readNonEmptyLine(f, line);
    { std::istringstream ss(line); ss >> cfg.maxDepth >> cfg.sqrtSamples; }
    if (cfg.maxDepth < 1) cfg.maxDepth = 1;
    if (cfg.sqrtSamples < 1) cfg.sqrtSamples = 1;

    f.close();
    return cfg;
}

void printDefaultConfig() {
    std::cout <<
        "1\n"
        "out/img_%d.data\n"
        "640 480 120\n"
        "7.0 3.0 0.0 2.0 1.0 2.0 6.0 1.0 0.0 0.0\n"
        "2.0 0.0 0.0 0.5 0.1 1.0 4.0 1.0 0.0 0.0\n"
        "2.0 0.0 0.0 1.0 0.0 0.0 1.0 0.9 0.1 3\n"
        "0.0 2.0 0.0 0.0 1.0 0.0 0.75 0.8 0.2 3\n"
        "0.0 0.0 0.0 0.0 0.7 0.7 0.5 0.7 0.3 2\n"
        "-5.0 -5.0 -1.0 -5.0 5.0 -1.0 5.0 5.0 -1.0 5.0 -5.0 -1.0 ~/floor.data 0.0 1.0 0.0 0.5\n"
        "2\n"
        "-10.0 0.0 10.0 1.0 1.0 1.0\n"
        "1.0 0.0 10.0 0.0 0.0 1.0\n"
        "6 1\n";
}


__device__ bool intersectConvex(const Ray& ray, const Polyhedron& poly,
                                 float& tEnter, float& tExit, int& enterFace) {
    tEnter = -1e30f;
    tExit = 1e30f;
    enterFace = -1;
    for (int i = 0; i < poly.faceCount; ++i) {
        Vec3 n = poly.planes[i].normal;
        float d = poly.planes[i].d;
        float denom = n.dot(ray.dir);
        float dist = d - n.dot(ray.origin);
        if (fabsf(denom) < 1e-6f) {
            if (dist < 0) return false;
            continue;
        }
        float t = dist / denom;
        if (denom > 0) { if (t < tExit) tExit = t; }
        else { if (t > tEnter) { tEnter = t; enterFace = i; } }
    }
    return (tEnter < tExit) && (tExit > 0);
}

__device__ Vec3 sampleFloorTexture(unsigned char* tex, int texW, int texH,
                                    float u, float v) {
    u = u - floorf(u);
    v = v - floorf(v);
    int px = (int)(u * texW);
    int py = (int)(v * texH);
    if (px < 0) px = 0;
    if (px >= texW) px = texW - 1;
    if (py < 0) py = 0;
    if (py >= texH) py = texH - 1;
    int idx = (py * texW + px) * 3;
    return Vec3(tex[idx+0] / 255.0f, tex[idx+1] / 255.0f, tex[idx+2] / 255.0f);
}

__device__ Ray generateRayGPU(const CameraParams& cam, float t,
                              float fx, float fy, int w, int h, float fovDeg) {
    float rc = cam.rc0 + cam.Acr * sinf(cam.wcr * t + cam.pcr);
    float zc = cam.zc0 + cam.Acz * sinf(cam.wcz * t + cam.pcz);
    float phic = cam.phic0 + cam.wcphi * t;
    float rn = cam.rn0 + cam.Anr * sinf(cam.wnr * t + cam.pnr);
    float zn = cam.zn0 + cam.Anz * sinf(cam.wnz * t + cam.pnz);
    float phin = cam.phin0 + cam.wnphi * t;

    Vec3 camPos(rc * cosf(phic), rc * sinf(phic), zc);
    Vec3 camTarget(rn * cosf(phin), rn * sinf(phin), zn);

    Vec3 diff = camTarget - camPos;
    if (diff.dot(diff) < 1e-6f || isnan(diff.x)) diff = Vec3(0, 0, -1);
    Vec3 forward = diff.normalize();

    Vec3 worldUp(0, 0, 1);
    if (fabsf(forward.z) > 0.99f) worldUp = Vec3(1, 0, 0);
    Vec3 right = forward.cross(worldUp).normalize();
    Vec3 up = right.cross(forward).normalize();

    float aspect = (float)w / h;
    float tanFov = tanf(fovDeg * 3.14159f / 360.0f);
    float u = (2.0f * fx / w - 1.0f) * tanFov * aspect;
    float v = (1.0f - 2.0f * fy / h) * tanFov;

    Vec3 dir = forward + right * u + up * v;
    return { camPos, dir.normalize() };
}

__device__ Vec3 traceRayGPU(Ray ray, int depth,
                              Polyhedron* polys, int polyCount,
                              Vec3* lights, int lightCount,
                              Vec3 bgColor, int maxDepth,
                              int ignoreObj,
                              Vec3 floorNormal, float floorD,
                              Vec3 floorTint, int floorHasTex,
                              unsigned char* floorTex, int floorTexW, int floorTexH) {
    if (depth >= maxDepth) return bgColor;

    float bestT = 1e30f;
    int bestObj = -1, bestFace = -1;
    bool inside = false;

    for (int i = 0; i < polyCount; ++i) {
        if (i == ignoreObj) continue;
        Vec3 oc = polys[i].center - ray.origin;
        float b = oc.dot(ray.dir);
        float c = oc.dot(oc) - polys[i].radius * polys[i].radius;
        if (b*b - c < 0) continue;
        float tE, tX; int faceIdx;
        if (intersectConvex(ray, polys[i], tE, tX, faceIdx)) {
            float t = (tE > 0) ? tE : tX;
            if (t > 0 && t < bestT) {
                bestT = t; bestObj = i; bestFace = faceIdx; inside = (tE < 0);
            }
        }
    }

    float tFloor = 1e30f;
    float denomFloor = floorNormal.dot(ray.dir);
    if (fabsf(denomFloor) > 1e-6f) {
        tFloor = (floorD - floorNormal.dot(ray.origin)) / denomFloor;
        if (tFloor < 0 || isnan(tFloor)) tFloor = 1e30f;
    }

    if (tFloor < bestT && tFloor < 1e20f) {
        Vec3 hit = ray.origin + ray.dir * tFloor;
        if (!isnan(hit.x) && !isnan(hit.y) && !isnan(hit.z)
            && hit.x >= -5.0f && hit.x <= 5.0f
            && hit.y >= -5.0f && hit.y <= 5.0f) {
            float u = (hit.x + 5.0f) / 10.0f;
            float v = (hit.y + 5.0f) / 10.0f;
            Vec3 texColor;
            if (floorHasTex) {
                texColor = sampleFloorTexture(floorTex, floorTexW, floorTexH, u, v);
            } else {
                int cu = (int)(u * 8);
                int cv = (int)(v * 8);
                texColor = ((cu + cv) % 2) ? Vec3(0.6f, 0.4f, 0.2f) : Vec3(0.3f, 0.15f, 0.05f);
            }
            return texColor * floorTint;
        }
    }

    if (bestObj < 0) return bgColor;

    Vec3 hitPoint = ray.origin + ray.dir * bestT;
    Vec3 normal = polys[bestObj].planes[bestFace].normal;
    if (normal.dot(ray.dir) > 0) { normal = normal * -1.0f; inside = true; }

    Vec3 baseColor = polys[bestObj].color;
    Vec3 localColor = baseColor * 0.25f;

    for (int l = 0; l < lightCount; ++l) {
        Vec3 lightDir = (lights[l] - hitPoint).normalize();
        float diff = fmaxf(0.0f, normal.dot(lightDir));
        localColor = localColor + baseColor * (diff * 1.2f);
    }
    for (int l = 0; l < polys[bestObj].lightCount; ++l) {
        Vec3 toLight = polys[bestObj].edgeLights[l] - hitPoint;
        float dist2 = toLight.dot(toLight);
        if (dist2 < 0.0001f) {  // радиус 0.1
            // Точка света
            float intensity = 1.0f - dist2 / 0.01f;
            localColor = localColor + Vec3(1.0f, 1.0f, 1.0f) * (intensity * 2.0f);
        }
        // Освещение от источника
        Vec3 lightDir = toLight.normalize();
        float diff = fmaxf(0.0f, normal.dot(lightDir));
        localColor = localColor + baseColor * (diff * 0.3f);
    }
    
    /* if (polys[bestObj].lightCount > 0) {
        Vec3 sumDir(0,0,0);
        for (int l = 0; l < polys[bestObj].lightCount; ++l) {
            sumDir = sumDir + (polys[bestObj].edgeLights[l] - hitPoint).normalize();
        }
        sumDir = sumDir.normalize();
        float diff = fmaxf(0.0f, normal.dot(sumDir));
        localColor = localColor + baseColor * (diff * 0.4f * fminf(polys[bestObj].lightCount, 4));
    } */
    float refl = polys[bestObj].reflectivity;
    float trans = polys[bestObj].transparency;

    Vec3 result = localColor;

    if (refl > 0.01f && depth + 1 < maxDepth) {
        Vec3 reflDir = ray.dir - normal * (2.0f * ray.dir.dot(normal));
        if (reflDir.dot(reflDir) > 1e-6f) {
            reflDir = reflDir.normalize();
            Ray reflRay = { hitPoint + normal * 1e-4f, reflDir };
            Vec3 reflColor = traceRayGPU(reflRay, depth+1, polys, polyCount,
                                           lights, lightCount, bgColor, maxDepth, bestObj,
                                           floorNormal, floorD, floorTint, floorHasTex,
                                           floorTex, floorTexW, floorTexH);
            if (!isnan(reflColor.x) && !isinf(reflColor.x)) {
                result = result + reflColor * refl;
            }
        }
    }
    if (trans > 0.01f && depth + 1 < maxDepth) {
    // Внутреннее отражение (эффект бесконечности)
    Vec3 inReflDir = ray.dir - normal * (2.0f * ray.dir.dot(normal));
    if (inReflDir.dot(inReflDir) > 1e-6f) {
        inReflDir = inReflDir.normalize();
        Vec3 offset = inside ? normal * -1e-4f : normal * 1e-4f;
        Ray inReflRay = { hitPoint + offset, inReflDir };
        Vec3 inReflColor = traceRayGPU(inReflRay, depth+1, polys, polyCount,
                                        lights, lightCount, bgColor, maxDepth, bestObj,
                                        floorNormal, floorD, floorTint, floorHasTex,
                                        floorTex, floorTexW, floorTexH);
        if (!isnan(inReflColor.x) && !isinf(inReflColor.x)) {
            result = result + inReflColor * trans * 0.95f; //result = result + inReflColor * trans * 0.8f;
        }
    }
    // Преломление (прохождение)
    Vec3 offset = inside ? normal * -1e-4f : normal * 1e-4f;
    Ray refrRay = { hitPoint + offset, ray.dir };
    Vec3 transColor = traceRayGPU(refrRay, depth+1, polys, polyCount,
                                    lights, lightCount, bgColor, maxDepth, bestObj,
                                    floorNormal, floorD, floorTint, floorHasTex,
                                    floorTex, floorTexW, floorTexH);
    if (!isnan(transColor.x) && !isinf(transColor.x)) {
        result = result + transColor * trans * 0.5f;
    }
    }
    /* if (trans > 0.01f && depth + 1 < maxDepth) {
        Vec3 offset = inside ? normal * -1e-4f : normal * 1e-4f;
        Ray refrRay = { hitPoint + offset, ray.dir };
        Vec3 transColor = traceRayGPU(refrRay, depth+1, polys, polyCount,
                                        lights, lightCount, bgColor, maxDepth, bestObj,
                                        floorNormal, floorD, floorTint, floorHasTex,
                                        floorTex, floorTexW, floorTexH);
        if (!isnan(transColor.x) && !isinf(transColor.x)) {
            result = result + transColor * trans;
        }
    } */

    if (isnan(result.x) || isnan(result.y) || isnan(result.z) ||
        isinf(result.x) || isinf(result.y) || isinf(result.z)) {
        return Vec3(1, 0, 1);
    }
    result.x = fminf(result.x, 1.0f); result.x = fmaxf(result.x, 0.0f);
    result.y = fminf(result.y, 1.0f); result.y = fmaxf(result.y, 0.0f);
    result.z = fminf(result.z, 1.0f); result.z = fmaxf(result.z, 0.0f);
    return result;
}

__global__ void renderKernel(Vec3* output, int width, int height,
                             Polyhedron* polys, int polyCount,
                             Vec3* lights, int lightCount,
                             CameraParams cam, float fovDeg,
                             int sqrtSamples, int maxDepth,
                             Vec3 floorNormal, float floorD,
                             Vec3 floorTint, int floorHasTex,
                             unsigned char* floorTex, int floorTexW, int floorTexH) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    float t = cam.pcphi;
    Vec3 color(0,0,0);
    Vec3 bg(0.02f, 0.02f, 0.1f);
    int sqrtS = sqrtSamples;
    if (sqrtS < 1) sqrtS = 1;

    for (int sy = 0; sy < sqrtS; ++sy) {
        for (int sx = 0; sx < sqrtS; ++sx) {
            float jx = (sx + 0.5f) / sqrtS;
            float jy = (sy + 0.5f) / sqrtS;
            Ray ray = generateRayGPU(cam, t, x + jx, y + jy, width, height, fovDeg);
            color = color + traceRayGPU(ray, 0, polys, polyCount, lights, lightCount, bg, maxDepth, -1,
                                         floorNormal, floorD, floorTint, floorHasTex,
                                         floorTex, floorTexW, floorTexH);
        }
    }
    color = color * (1.0f / (sqrtS * sqrtS));
    if (isnan(color.x) || isnan(color.y) || isnan(color.z) ||
        isinf(color.x) || isinf(color.y) || isinf(color.z)) {
        color = Vec3(1, 0, 1);
    }
    color.x = fminf(color.x, 1.0f);
    color.y = fminf(color.y, 1.0f);
    color.z = fminf(color.z, 1.0f);
    output[y * width + x] = color;
}


static Vec3 traceRayCPUImpl(Ray ray, int depth, Polyhedron* polys, int polyCount,
                            Vec3* lights, int lightCount, Vec3 bg, int maxDepth) {
    if (depth >= maxDepth) return bg;
    float bestT = 1e30f;
    int bestObj = -1, bestFace = -1;
    bool inside = false;
    for (int i = 0; i < polyCount; ++i) {
        float tE = -1e30f, tX = 1e30f;
        int faceIdx = -1;
        bool hit = true;
        for (int f = 0; f < polys[i].faceCount; ++f) {
            Vec3 n = polys[i].planes[f].normal;
            float d = polys[i].planes[f].d;
            float denom = n.dot(ray.dir);
            float dist = d - n.dot(ray.origin);
            if (fabsf(denom) < 1e-6f) {
                if (dist < 0) { hit = false; break; }
                continue;
            }
            float t = dist / denom;
            if (denom > 0) { if (t < tX) tX = t; }
            else { if (t > tE) { tE = t; faceIdx = f; } }
        }
        if (!hit || tE >= tX || tX <= 0) continue;
        float t = (tE > 0) ? tE : tX;
        if (t > 0 && t < bestT) {
            bestT = t; bestObj = i; bestFace = faceIdx; inside = (tE < 0);
        }
    }
    if (bestObj < 0) return bg;

    Vec3 hitPoint = ray.origin + ray.dir * bestT;
    Vec3 normal = polys[bestObj].planes[bestFace].normal;
    if (normal.dot(ray.dir) > 0) { normal = normal * -1.0f; inside = true; }

    Vec3 baseColor = polys[bestObj].color;
    Vec3 local = baseColor * 0.25f;
    for (int l = 0; l < lightCount; ++l) {
        Vec3 ld = (lights[l] - hitPoint).normalize();
        float diff = fmaxf(0.0f, normal.dot(ld));
        local = local + baseColor * (diff * 1.2f);
    }
    if (polys[bestObj].lightCount > 0) {
        Vec3 sumDir(0,0,0);
        for (int l = 0; l < polys[bestObj].lightCount; ++l) {
            sumDir = sumDir + (polys[bestObj].edgeLights[l] - hitPoint).normalize();
        }
        sumDir = sumDir.normalize();
        float diff = fmaxf(0.0f, normal.dot(sumDir));
        local = local + baseColor * (diff * 0.4f * fminf(polys[bestObj].lightCount, 4));
    }
        
    
    local.x = fminf(local.x, 1.0f);
    local.y = fminf(local.y, 1.0f);
    local.z = fminf(local.z, 1.0f);

    float refl = polys[bestObj].reflectivity;
    float trans = polys[bestObj].transparency;
    if (refl < 0.01f && trans < 0.01f) return local;

    Vec3 result = local;
    if (refl > 0.01f && depth + 1 < maxDepth) {
        Vec3 rd = ray.dir - normal * (2.0f * ray.dir.dot(normal));
        if (rd.dot(rd) > 1e-6f) {
            rd = rd.normalize();
            result = result + traceRayCPUImpl({hitPoint + normal * 1e-4f, rd}, depth+1,
                                              polys, polyCount, lights, lightCount, bg, maxDepth) * refl;
        }
    }
    if (trans > 0.01f && depth + 1 < maxDepth) {
        Vec3 off = inside ? normal * -1e-4f : normal * 1e-4f;
        result = result + traceRayCPUImpl({hitPoint + off, ray.dir}, depth+1,
                                          polys, polyCount, lights, lightCount, bg, maxDepth) * trans;
    }
    if (isnan(result.x) || isnan(result.y) || isnan(result.z) ||
        isinf(result.x) || isinf(result.y) || isinf(result.z)) {
        return Vec3(1, 0, 1);
    }
    result.x = fminf(result.x, 1.0f); result.x = fmaxf(result.x, 0.0f);
    result.y = fminf(result.y, 1.0f); result.y = fmaxf(result.y, 0.0f);
    result.z = fminf(result.z, 1.0f); result.z = fmaxf(result.z, 0.0f);
    return result;
}

Vec3 traceRayCPU(Ray ray, int depth, Polyhedron* polys, int polyCount,
                 Vec3* lights, int lightCount, Vec3 bg) {
    return traceRayCPUImpl(ray, depth, polys, polyCount, lights, lightCount, bg, MAX_DEPTH);
}

static Ray generateRayCPU(const CameraParams& cam, float t,
                          float fx, float fy, int w, int h, float fovDeg) {
    float rc = cam.rc0 + cam.Acr * sinf(cam.wcr * t + cam.pcr);
    float zc = cam.zc0 + cam.Acz * sinf(cam.wcz * t + cam.pcz);
    float phic = cam.phic0 + cam.wcphi * t;
    float rn = cam.rn0 + cam.Anr * sinf(cam.wnr * t + cam.pnr);
    float zn = cam.zn0 + cam.Anz * sinf(cam.wnz * t + cam.pnz);
    float phin = cam.phin0 + cam.wnphi * t;

    Vec3 camPos(rc * cosf(phic), rc * sinf(phic), zc);
    Vec3 camTarget(rn * cosf(phin), rn * sinf(phin), zn);

    Vec3 diff = camTarget - camPos;
    if (diff.dot(diff) < 1e-6f || isnan(diff.x)) diff = Vec3(0, 0, -1);
    Vec3 forward = diff.normalize();

    Vec3 worldUp(0, 0, 1);
    if (fabsf(forward.z) > 0.99f) worldUp = Vec3(1, 0, 0);
    Vec3 right = forward.cross(worldUp).normalize();
    Vec3 up = right.cross(forward).normalize();

    float aspect = (float)w / h;
    float tanFov = tanf(fovDeg * 3.14159f / 360.0f);
    float u = (2.0f * fx / w - 1.0f) * tanFov * aspect;
    float v = (1.0f - 2.0f * fy / h) * tanFov;

    Vec3 dir = forward + right * u + up * v;
    return { camPos, dir.normalize() };
}

static void saveRawRGB(const char* path, const std::vector<Vec3>& img, int w, int h) {
    FILE* f = fopen(path, "wb");
    if (!f) { fprintf(stderr, "Cannot open %s\n", path); return; }
    std::vector<unsigned char> buf(w * h * 3);
    for (int i = 0; i < w * h; ++i) {
        buf[i*3+0] = (unsigned char)(fminf(1.0f, fmaxf(0.0f, img[i].x)) * 255);
        buf[i*3+1] = (unsigned char)(fminf(1.0f, fmaxf(0.0f, img[i].y)) * 255);
        buf[i*3+2] = (unsigned char)(fminf(1.0f, fmaxf(0.0f, img[i].z)) * 255);
    }
    fwrite(buf.data(), 1, buf.size(), f);
    fclose(f);
}

int main(int argc, char** argv) {
    std::string mode = "gpu";
    std::string inputFile;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--cpu") mode = "cpu";
        else if (a == "--gpu") mode = "gpu";
        else if (a == "--default") { printDefaultConfig(); return 0; }
        else inputFile = a;
    }

    SceneConfig cfg;
    if (inputFile.empty()) {
        std::cerr << "[MAIN] No input file.\n";
        return 1;
    } else {
        cfg = parseInputFile(inputFile);
    }

    int w = cfg.width, h = cfg.height;

    std::string outPath = cfg.outputPath;
    size_t slash = outPath.find_last_of('/');
    if (slash != std::string::npos) {
        std::string dir = outPath.substr(0, slash);
        std::string cmd = "mkdir -p " + dir;
        int mkdirRc = system(cmd.c_str());
        (void)mkdirRc;
    }

    unsigned char* d_floorTex = nullptr;
    int floorTexW = 0, floorTexH = 0, floorHasTex = 0;
    if (cfg.floor.hasTexture) {
        size_t texSize = cfg.floor.texData.size();
        cudaMalloc(&d_floorTex, texSize);
        cudaMemcpy(d_floorTex, cfg.floor.texData.data(), texSize, cudaMemcpyHostToDevice);
        floorTexW = cfg.floor.texW;
        floorTexH = cfg.floor.texH;
        floorHasTex = 1;
    }

    for (int frame = 0; frame < cfg.frameCount; ++frame) {
        float t = 2.0f * 3.14159f * frame / (cfg.frameCount > 1 ? cfg.frameCount : 1);
        std::vector<Vec3> image(w * h);

        auto start = std::chrono::high_resolution_clock::now();
        long long totalRays = 0;
        int sqrtS = cfg.sqrtSamples > 0 ? cfg.sqrtSamples : 1;

        if (mode == "cpu") {
            for (int y = 0; y < h; ++y) {
                for (int x = 0; x < w; ++x) {
                    Vec3 color(0,0,0);
                    for (int sy = 0; sy < sqrtS; ++sy) {
                        for (int sx = 0; sx < sqrtS; ++sx) {
                            Ray ray = generateRayCPU(cfg.cam, t,
                                x + (sx + 0.5f) / sqrtS,
                                y + (sy + 0.5f) / sqrtS, w, h, cfg.fovDeg);
                            color = color + traceRayCPUImpl(ray, 0,
                                cfg.bodies, 3, cfg.lights, cfg.lightCount,
                                Vec3(0,0,0), cfg.maxDepth);
                            totalRays++;
                        }
                    }
                    image[y*w + x] = color * (1.0f / (sqrtS * sqrtS));
                }
            }
        } else {
            Polyhedron* d_polys;
            Vec3* d_lights;
            Vec3* d_out;
            cudaMalloc(&d_polys, 3 * sizeof(Polyhedron));
            cudaMalloc(&d_lights, 4 * sizeof(Vec3));
            cudaMalloc(&d_out, w * h * sizeof(Vec3));
            cudaMemcpy(d_polys, cfg.bodies, 3 * sizeof(Polyhedron), cudaMemcpyHostToDevice);
            cudaMemcpy(d_lights, cfg.lights, 4 * sizeof(Vec3), cudaMemcpyHostToDevice);

            CameraParams camCopy = cfg.cam;
            camCopy.pcphi = t;

            dim3 block(16, 16);
            dim3 grid((w + 15) / 16, (h + 15) / 16);

            cudaEvent_t gs, ge;
            cudaEventCreate(&gs); cudaEventCreate(&ge);
            cudaEventRecord(gs);
            renderKernel<<<grid, block>>>(d_out, w, h, d_polys, 3, d_lights,
                                           cfg.lightCount, camCopy, cfg.fovDeg,
                                           sqrtS, cfg.maxDepth,
                                           cfg.floor.normal, cfg.floor.d,
                                           cfg.floor.tint, floorHasTex,
                                           d_floorTex, floorTexW, floorTexH);
            cudaEventRecord(ge);
            cudaEventSynchronize(ge);
            cudaDeviceSynchronize();
            fflush(stdout);

            Vec3* hostOut = new Vec3[w * h];
            cudaMemcpy(hostOut, d_out, w * h * sizeof(Vec3), cudaMemcpyDeviceToHost);
            for (int i = 0; i < w * h; ++i) image[i] = hostOut[i];
            delete[] hostOut;

            totalRays = (long long)w * h * sqrtS * sqrtS;
            cudaFree(d_polys); cudaFree(d_lights); cudaFree(d_out);
        }

        auto end = std::chrono::high_resolution_clock::now();
        double ms = std::chrono::duration<double, std::milli>(end - start).count();
        printf("%d\t%.2f\t%lld\n", frame, ms, totalRays);
        fflush(stdout);

        char filename[1024];
        snprintf(filename, sizeof(filename), cfg.outputPath.c_str(), frame);
        saveRawRGB(filename, image, w, h);
    }

    if (d_floorTex) cudaFree(d_floorTex);
    return 0;
}