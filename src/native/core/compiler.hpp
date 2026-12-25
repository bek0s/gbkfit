#pragma once

// How the functions of the kernels compile

// Out of line on a GPU: the code of a rare trait, whose registers would
// otherwise slow the kernels of every component that could take it (e.g.
// the tabulated heights, see rh_trait_table_pdf: inlined in the switch of
// the heights, 22-37% for thick disks of none). The host inlines it at no
// cost, and out of line there, the switch of the heights is slower.
#if defined(__CUDACC__)
#define GBKFIT_NOINLINE __noinline__
#else
#define GBKFIT_NOINLINE
#endif

// Inline on a GPU: a function that a kernel calls in its loop, which out
// of line would be a call each time, its values in local memory (e.g.
// the evaluation of a ring of a smooth disk, see SmdiskVoxel::next, which
// the compiler stops inlining as it grows)
#if defined(__CUDACC__)
#define GBKFIT_INLINE __forceinline__
#else
#define GBKFIT_INLINE inline
#endif
