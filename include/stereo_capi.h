#ifndef STEREO_CAPI_H
#define STEREO_CAPI_H
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct stereo_ctx stereo_ctx;
/* ABI version. 3: added stereo_capi_depth_dense, stereo_capi_points, stereo_capi_free_bytes.
   4: added stereo_capi_load_nested (two-branch metric model).
   5: added stereo_capi_points_multi (fused multi-view cloud) + stereo_capi_gaussians.
   6: added stereo_capi_points_stream (sliding-window streaming cloud); removed the
      unused stereo_capi_depth_pose_multi.
   7: stereo_capi_gaussians also returns the input camera intrinsics + processed size
      (out_intr[9], out_w, out_h) so the viewer can render from the input view.
   8: stereo_capi_points_stream gained a `metric` flag (rescale the streamed cloud to
      metres via the nested metric branch; requires a stereo_capi_load_nested ctx).
   9: added stereo_capi_stream_last_poses — per-input-frame camera poses from the last
      stereo_capi_points_stream call (for the viewer flythrough).
   10: added stereo_capi_set_fuse_params — scene-relative TSDF voxel/truncation knobs for
      the next streamed fuse (exposed as viewer sliders).
   11: added stereo_capi_points_stream_buffer — in-memory frame variant of points_stream
      for live-camera / real-time pipelines (JPEG/PNG buffers, no temp files).
   12: packed de-ghosting / fusion / metric knobs into stereo_stream_params so the stream
      functions stay under the purego 15-arg ceiling (was 18 params, now 9).
   13: added explicit device-aware load entry points; device selection is global
      runtime configuration and independent from the loaded model. */
typedef struct { const unsigned char* data; int len; } stereo_buffer_frame;
/* Streaming parameters pack. Collapses 10 scalars into one struct so the stream
   functions fit within purego's 15-arg limit on Windows x64. Defaults (0="use C
   default"): chunk_size=12, overlap=3, conf_pct=55, point_size=1.2, budget=0 (uncap),
   icp/loop/fuse/metric=0, fuse_voxel_m/frac/trunc=0 (C-side defaults). */
typedef struct {
    int    chunk_size, overlap, global_budget;
    double conf_pct;
    float  point_size;
    int    icp_refine, loop_close, fuse, metric;
    double fuse_voxel_m, fuse_voxel_frac, fuse_trunc_mult;
} stereo_stream_params;
int         stereo_capi_abi_version(void);
/* (deprecated no-op; fuse knobs are now in stereo_stream_params.) */
void        stereo_capi_set_fuse_params(stereo_ctx* ctx, double voxel_frac, double trunc_mult);
stereo_ctx*     stereo_capi_load(const char* gguf_path, int n_threads);
stereo_ctx*     stereo_capi_load_nested(const char* anyview_gguf, const char* metric_gguf, int n_threads);
/* Explicit runtime backend selection; independent from model type. The legacy
   load functions default to CPU. */
stereo_ctx*     stereo_capi_load_device(const char* gguf_path, int n_threads, const char* device);
stereo_ctx*     stereo_capi_load_nested_device(const char* anyview_gguf, const char* metric_gguf,
                                               int n_threads, const char* device);
void        stereo_capi_free(stereo_ctx* ctx);
char*       stereo_capi_info_json(stereo_ctx* ctx);
void        stereo_capi_free_string(char* s);
const char* stereo_capi_last_error(stereo_ctx* ctx);
float* stereo_capi_depth_path(stereo_ctx* ctx, const char* image_path, int* out_h, int* out_w);
void   stereo_capi_free_floats(float* p);
int stereo_capi_pose_path(stereo_ctx* ctx, const char* image_path, float out_ext[12], float out_intr[9]);
int stereo_capi_export_glb(stereo_ctx* ctx, const char* image_path, const char* out_glb);
int stereo_capi_export_colmap(stereo_ctx* ctx, const char* image_path, const char* out_dir, int binary);
int stereo_capi_depth_dense(stereo_ctx* ctx, const char* image_path, int* out_h, int* out_w,
                        float** out_depth, float** out_conf, float** out_sky,
                        float out_ext[12], float out_intr[9], int* out_is_metric);
int stereo_capi_points(stereo_ctx* ctx, const char* image_path, float conf_thresh,
                   int* out_n, float** out_xyz, unsigned char** out_rgb);
void stereo_capi_free_bytes(unsigned char* p);
int stereo_capi_points_multi(stereo_ctx* ctx, const char** image_paths, int n_images,
                         double conf_pct, float point_size,
                         int* out_n, int* out_counts,
                         float** out_xyz, unsigned char** out_rgb, float** out_radius);
/* Sliding-window streaming (files). params is a stereo_stream_params (ABI 12, packed).
   Frame poses retrieved via stereo_capi_stream_last_poses. */
int stereo_capi_points_stream(stereo_ctx* ctx, const char** image_paths, int n_images,
                          const stereo_stream_params* params,
                          int* out_n, int* out_counts,
                          float** out_xyz, unsigned char** out_rgb, float** out_radius);
int stereo_capi_stream_last_poses(stereo_ctx* ctx, float** out_pos, float** out_fwd, int* out_nframes);
/* In-memory frame variant of points_stream (ABI 12, packed params). */
int stereo_capi_points_stream_buffer(stereo_ctx* ctx, const stereo_buffer_frame* frames, int n_images,
                                  const stereo_stream_params* params,
                                  int* out_n, int* out_counts,
                                  float** out_xyz, unsigned char** out_rgb, float** out_radius);
int stereo_capi_gaussians(stereo_ctx* ctx, const char* image_path, int* out_n,
                      float** out_xyz, float** out_scale, float** out_quat,
                      float** out_rgb, float** out_opacity,
                      float* out_intr, int* out_w, int* out_h);
#ifdef __cplusplus
}
#endif
#endif
