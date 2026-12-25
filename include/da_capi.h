#ifndef DA_CAPI_H
#define DA_CAPI_H
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct da_ctx da_ctx;
/* ABI version. 3: added da_capi_depth_dense, da_capi_points, da_capi_free_bytes.
   4: added da_capi_load_nested (two-branch metric model).
   5: added da_capi_points_multi (fused multi-view cloud) + da_capi_gaussians.
   6: added da_capi_points_stream (sliding-window streaming cloud); removed the
      unused da_capi_depth_pose_multi.
   7: da_capi_gaussians also returns the input camera intrinsics + processed size
      (out_intr[9], out_w, out_h) so the viewer can render from the input view.
   8: da_capi_points_stream gained a `metric` flag (rescale the streamed cloud to
      metres via the nested metric branch; requires a da_capi_load_nested ctx).
   9: added da_capi_stream_last_poses — per-input-frame camera poses from the last
      da_capi_points_stream call (for the viewer flythrough).
   10: added da_capi_set_fuse_params — scene-relative TSDF voxel/truncation knobs for
      the next streamed fuse (exposed as viewer sliders).
   11: added da_capi_points_stream_buffer — in-memory frame variant of points_stream
      for live-camera / real-time pipelines (JPEG/PNG buffers, no temp files).
   12: packed de-ghosting / fusion / metric knobs into da_stream_params so the stream
      functions stay under the purego 15-arg ceiling (was 18 params, now 9).
   13: added explicit device-aware load entry points; device selection is global
      runtime configuration and independent from the loaded model. */
typedef struct { const unsigned char* data; int len; } da_buffer_frame;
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
} da_stream_params;
int         da_capi_abi_version(void);
/* (deprecated no-op; fuse knobs are now in da_stream_params.) */
void        da_capi_set_fuse_params(da_ctx* ctx, double voxel_frac, double trunc_mult);
da_ctx*     da_capi_load(const char* gguf_path, int n_threads);
da_ctx*     da_capi_load_nested(const char* anyview_gguf, const char* metric_gguf, int n_threads);
/* Explicit runtime backend selection. `device` is independent of the model;
   NULL/empty/"cpu" uses CPU, "auto" discovers an accelerator, and a registered
   ggml device name selects that device. The legacy loads default to CPU. */
da_ctx*     da_capi_load_device(const char* gguf_path, int n_threads, const char* device);
da_ctx*     da_capi_load_nested_device(const char* anyview_gguf, const char* metric_gguf,
                                       int n_threads, const char* device);
void        da_capi_free(da_ctx* ctx);
char*       da_capi_info_json(da_ctx* ctx);
void        da_capi_free_string(char* s);
const char* da_capi_last_error(da_ctx* ctx);
float* da_capi_depth_path(da_ctx* ctx, const char* image_path, int* out_h, int* out_w);
void   da_capi_free_floats(float* p);
int da_capi_pose_path(da_ctx* ctx, const char* image_path, float out_ext[12], float out_intr[9]);
int da_capi_export_glb(da_ctx* ctx, const char* image_path, const char* out_glb);
int da_capi_export_colmap(da_ctx* ctx, const char* image_path, const char* out_dir, int binary);
int da_capi_depth_dense(da_ctx* ctx, const char* image_path, int* out_h, int* out_w,
                        float** out_depth, float** out_conf, float** out_sky,
                        float out_ext[12], float out_intr[9], int* out_is_metric);
int da_capi_points(da_ctx* ctx, const char* image_path, float conf_thresh,
                   int* out_n, float** out_xyz, unsigned char** out_rgb);
void da_capi_free_bytes(unsigned char* p);
int da_capi_points_multi(da_ctx* ctx, const char** image_paths, int n_images,
                         double conf_pct, float point_size,
                         int* out_n, int* out_counts,
                         float** out_xyz, unsigned char** out_rgb, float** out_radius);
/* Sliding-window streaming (files). params is a da_stream_params (ABI 12, packed).
   Frame poses retrieved via da_capi_stream_last_poses. */
int da_capi_points_stream(da_ctx* ctx, const char** image_paths, int n_images,
                          const da_stream_params* params,
                          int* out_n, int* out_counts,
                          float** out_xyz, unsigned char** out_rgb, float** out_radius);
int da_capi_stream_last_poses(da_ctx* ctx, float** out_pos, float** out_fwd, int* out_nframes);
/* In-memory frame variant of points_stream (ABI 12, packed params). */
int da_capi_points_stream_buffer(da_ctx* ctx, const da_buffer_frame* frames, int n_images,
                                  const da_stream_params* params,
                                  int* out_n, int* out_counts,
                                  float** out_xyz, unsigned char** out_rgb, float** out_radius);
int da_capi_gaussians(da_ctx* ctx, const char* image_path, int* out_n,
                      float** out_xyz, float** out_scale, float** out_quat,
                      float** out_rgb, float** out_opacity,
                      float* out_intr, int* out_w, int* out_h);
#ifdef __cplusplus
}
#endif
#endif
