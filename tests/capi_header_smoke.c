#include "stereo_capi.h"

int main(void) {
    stereo_stream_params params = {0};
    stereo_buffer_frame frame = {0, 0};
    return (params.chunk_size == 0 && frame.len == 0) ? 0 : 1;
}
