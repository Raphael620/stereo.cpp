#include "stereo_geometry.hpp"
#include <cassert>
#include <cmath>
#include <fstream>
#include <cstdio>

int main() {
    using namespace stereo;
    PinholeCamera c{2,2,4,2,0,0};
    c.w2c[3] = 1;
    DepthMap z;
    assert(metric_depth({1,0,NAN,2}, c, 0.5f, z));
    assert(z.kind == DepthKind::ZMeters && z.values == std::vector<float>({2,0,0,1}));
    PointCloud pts;
    assert(unproject(z,c,pts));
    assert(pts.scale == SceneScale::Meters);
    assert(pts.xyz == std::vector<float>({-1,0,2, -0.75f,0.5f,1}));
    assert(export_xyz_ply("geometry-test.ply",pts));
    {
        std::ifstream file("geometry-test.ply");
        std::string line;
        while (std::getline(file,line) && line!="end_header") {}
        assert(std::getline(file,line) && line=="-1 0 2");
        assert(std::getline(file,line) && line=="-0.75 0.5 1");
    }
    std::remove("geometry-test.ply");
    pts.xyz.insert(pts.xyz.end(), {-1,0,4, -1,0,-1, NAN,0,1, 50,0,1});
    DepthMap roundtrip;
    assert(project_depth(pts,c,roundtrip) && z.values == roundtrip.values);
    assert(!metric_depth({1,1,1,1},c,0,z));
    assert(!metric_depth({1},c,1,z));
    assert(z.values == roundtrip.values);
    auto bad = c;
    bad.w2c[0] = -1;
    assert(!unproject(z,bad,pts));
    bad.w2c[0] = 2;
    assert(!unproject(z,bad,pts));
    for (auto kind : {DepthKind::Relative,DepthKind::RelativeInverse,DepthKind::Unknown}) {
        z.kind = kind;
        assert(!unproject(z,c,pts) && pts.xyz.size()==18);
    }
    GaussianScene scene;
    scene.N = 1;
    scene.scale = SceneScale::ModelUnits;
    scene.means = {0,0,1};
    assert(gaussian_centers(scene,pts) && pts.scale == scene.scale && pts.xyz == scene.means);
    assert(!project_depth(pts,c,z));
    assert(!export_xyz_ply("geometry-test.ply",pts));
    scene.N = 2;
    assert(!gaussian_centers(scene,pts));
    return 0;
}
