// One SM120 module for an eval's full packed QSA pipeline.
#include "gdn_projection.cu"
#include "qsa_full_projection.cu"
#include "qsa_index.cu"
// Keep last: the standalone selected entry exposes its unnamed-namespace
// constants to unqualified lookup for the remainder of this translation unit.
#include "qsa_selected_f32.cu"
