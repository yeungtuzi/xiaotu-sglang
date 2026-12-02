/***************************************************************************************************
 * Generalized MP31 TME SQMMA Warp-Specialized Block-Scaling FP8 Collective Mainloop
 * Based on Moore Threads MUTLASS mp31_mma_tme_sqmma_ss_warpspecialized_scaling.hpp (BSD-3-Clause),
 * extended to support:
 *   1. ScalePromotionInterleave = ScaleGranularityK / TileK >= 1 (e.g. GK=64,128,256,512 with BK=64)
 *   2. Exact bounds guard on scale_k_iter (never reads past num_scale_groups - 1)
 *   3. Rvalue/typo fixes in ScaleMsPerTile==1 / ScaleNsPerTile==1 paths (enables 128x128x64, etc.)
 **************************************************************************************************/
#pragma once

#include "mutlass/mutlass.h"
#include "mutlass/gemm/dispatch_policy.hpp"
#include "mutlass/gemm/collective/scaling_accumulation.hpp"
#include "mutlass/pipeline/pipeline.hpp"
#include "mute/atom/mma_atom.hpp"

namespace mutlass::gemm {

template<
  int Stages_,
  int ScaleGranularityM_ = 0,
  int ScaleGranularityN_ = 0,
  int ScaleGranularityK_ = 0
>
struct KernelTmeWarpSpecializedFastScaledAccum : KernelTmeWarpSpecialized {
  static constexpr int Stages = Stages_;
  static constexpr int ScaleGranularityM = ScaleGranularityM_;
  static constexpr int ScaleGranularityN = ScaleGranularityN_;
  static constexpr int ScaleGranularityK = ScaleGranularityK_;
};

template <
  int Stages_,
  class KernelSchedule_,
  int ScaleGranularityM_,
  int ScaleGranularityN_,
  int ScaleGranularityK_
>
struct MainloopMp31TmeSqmmaBlockWarpSpecializedFastScalingFP8
  : MainloopMp31TmeSqmmaWarpSpecialized<Stages_, KernelSchedule_> {
  static constexpr int ScaleGranularityM = ScaleGranularityM_;
  static constexpr int ScaleGranularityN = ScaleGranularityN_;
  static constexpr int ScaleGranularityK = ScaleGranularityK_;
};

} // namespace mutlass::gemm

namespace mutlass::gemm::collective {

using namespace mute;

template <
  class ElementA,
  class GmemLayoutATag,
  int AlignmentA,
  class ElementB,
  class GmemLayoutBTag,
  int AlignmentB,
  class ElementAccumulator,
  class TileShape_MNK,
  class ClusterShape_MNK,
  class StageCountType,
  int ScaleGranularityM,
  int ScaleGranularityN,
  int ScaleGranularityK,
  int PolicyStages_
>
struct CollectiveBuilder<
  arch::Mp31,
  arch::OpClassTensorOp,
  ElementA,
  GmemLayoutATag,
  AlignmentA,
  ElementB,
  GmemLayoutBTag,
  AlignmentB,
  ElementAccumulator,
  TileShape_MNK,
  ClusterShape_MNK,
  StageCountType,
  KernelTmeWarpSpecializedFastScaledAccum<PolicyStages_, ScaleGranularityM, ScaleGranularityN, ScaleGranularityK>
> {
  using KernelScheduleType = KernelTmeWarpSpecializedFastScaledAccum<PolicyStages_, ScaleGranularityM, ScaleGranularityN, ScaleGranularityK>;

  static_assert(is_static<TileShape_MNK>::value);
  static_assert(is_static<ClusterShape_MNK>::value);
  static_assert(detail::is_aligned<ElementA, AlignmentA, ElementB, AlignmentB, detail::tme_alignment_bytes>(),
      "Should meet TME alignment requirement");
  static constexpr bool IsFP8Input = detail::is_input_fp8<ElementA, ElementB>();
  static_assert(IsFP8Input, "FastScaledAccum is only compatible with FP8.");

  using ElementAMma = mute::conditional_t<mute::is_same_v<ElementA, float>, tfloat32_t, ElementA>;
  using ElementBMma = mute::conditional_t<mute::is_same_v<ElementB, float>, tfloat32_t, ElementB>;

  static constexpr mute::TCE::Major SqmmaMajorA = detail::sqmma_ss_tag_to_major_A<GmemLayoutATag>();
  static constexpr mute::TCE::Major SqmmaMajorB = detail::sqmma_ss_tag_to_major_B<GmemLayoutBTag>();

  using MaxInstructionM = Int<128>;
  using SqmmaOp = decltype(mute::MP31::SQMMA::ss_op_selector<ElementA, ElementB, ElementAccumulator, TileShape_MNK, SqmmaMajorA, SqmmaMajorB, MaxInstructionM>());
  using TiledMma = decltype(detail::mp31_make_sqmma_tiled_mma<TileShape_MNK, SqmmaOp>());

  using GmemTiledCopyA = MP31_TME_LOAD;
  using GmemTiledCopyB = MP31_TME_LOAD;

  using SmemLayoutAtomA = decltype(detail::ss_smem_selector_A<SqmmaMajorA, ElementAMma, SqmmaOp, TileShape_MNK>());
  using SmemLayoutAtomB = decltype(detail::ss_smem_selector_B<SqmmaMajorB, ElementBMma, SqmmaOp, TileShape_MNK>());

  using SmemCopyAtomA = void;
  using SmemCopyAtomB = void;

  static constexpr int PipelineStages = detail::compute_stage_count_or_override<detail::mp31_smem_capacity_bytes, ElementAMma, ElementBMma, TileShape_MNK>(StageCountType{});

  using DispatchPolicy = MainloopMp31TmeSqmmaBlockWarpSpecializedFastScalingFP8<PipelineStages, KernelScheduleType, ScaleGranularityM, ScaleGranularityN, ScaleGranularityK>;

  using CollectiveOp = CollectiveMma<
      DispatchPolicy,
      TileShape_MNK,
      ElementA,
      TagToStrideA_t<GmemLayoutATag>,
      ElementB,
      TagToStrideB_t<GmemLayoutBTag>,
      TiledMma,
      GmemTiledCopyA,
      SmemLayoutAtomA,
      SmemCopyAtomA,
      mute::identity,
      GmemTiledCopyB,
      SmemLayoutAtomB,
      SmemCopyAtomB,
      mute::identity
  >;
};

template <
  int Stages,
  class KernelSchedule,
  int ScaleGranularityM_,
  int ScaleGranularityN_,
  int ScaleGranularityK_,
  class TileShape_,
  class ElementA_,
  class StrideA_,
  class ElementB_,
  class StrideB_,
  class TiledMma_,
  class GmemTiledCopyA_,
  class SmemLayoutAtomA_,
  class SmemCopyAtomA_,
  class TransformA_,
  class GmemTiledCopyB_,
  class SmemLayoutAtomB_,
  class SmemCopyAtomB_,
  class TransformB_>
struct CollectiveMma<
    MainloopMp31TmeSqmmaBlockWarpSpecializedFastScalingFP8<Stages, KernelSchedule, ScaleGranularityM_, ScaleGranularityN_, ScaleGranularityK_>,
    TileShape_,
    ElementA_,
    StrideA_,
    ElementB_,
    StrideB_,
    TiledMma_,
    GmemTiledCopyA_,
    SmemLayoutAtomA_,
    SmemCopyAtomA_,
    TransformA_,
    GmemTiledCopyB_,
    SmemLayoutAtomB_,
    SmemCopyAtomB_,
    TransformB_>
{
  using DispatchPolicy = MainloopMp31TmeSqmmaBlockWarpSpecializedFastScalingFP8<Stages, KernelSchedule, ScaleGranularityM_, ScaleGranularityN_, ScaleGranularityK_>;
  using TileShape = TileShape_;
  using ElementA = ElementA_;
  using StrideA = StrideA_;
  using ElementB = ElementB_;
  using StrideB = StrideB_;
  using TiledMma = TiledMma_;
  using ElementAccumulator = typename TiledMma::ValTypeC;
  using ElementBlockScale = ElementAccumulator;
  using GmemTiledCopyA = GmemTiledCopyA_;
  using GmemTiledCopyB = GmemTiledCopyB_;
  using SmemLayoutAtomA = SmemLayoutAtomA_;
  using SmemLayoutAtomB = SmemLayoutAtomB_;
  using SmemCopyAtomA = SmemCopyAtomA_;
  using SmemCopyAtomB = SmemCopyAtomB_;
  using TransformA = TransformA_;
  using TransformB = TransformB_;
  using ArchTag = typename DispatchPolicy::ArchTag;

  static constexpr int NumTCEWarps = size(TiledMma{}) / mutlass::NumThreadsPerWarp;
  static constexpr int NumTCEWarpSquads = size(TiledMma{}) / mutlass::NumThreadsPerWarpSquad;

  using MainloopPipelineData = mutlass::Mp31PipelineTmeAsync<DispatchPolicy::Stages>;
  using PipelineDataParams = typename MainloopPipelineData::Params;
  using MainloopPipelineSequence = mutlass::OrderedSequenceBarrier<1, NumTCEWarpSquads>;
  using PipelineSequenceParams = typename MainloopPipelineSequence::Params;
  using PipelineState  = typename mutlass::PipelineState<DispatchPolicy::Stages>;

  static constexpr int ScaleGranularityM = ScaleGranularityM_ == 0 ? size<0>(TileShape{}) : ScaleGranularityM_;
  static constexpr int ScaleGranularityN = ScaleGranularityN_ == 0 ? size<1>(TileShape{}) : ScaleGranularityN_;
  static constexpr int ScaleGranularityK = ScaleGranularityK_ == 0 ? size<2>(TileShape{}) : ScaleGranularityK_;

  static constexpr int ScaleMsPerTile = size<0>(TileShape{}) / ScaleGranularityM;
  static constexpr int ScaleNsPerTile = size<1>(TileShape{}) / ScaleGranularityN;
  static constexpr int ScalePromotionInterleave = ScaleGranularityK / size<2>(TileShape{});
  static constexpr int NumBarriers = MainloopPipelineData::NumBarriers + MainloopPipelineSequence::NumBarriers;

  static_assert((size<0>(TileShape{}) % ScaleGranularityM) == 0, "Scaling granularity M must divide tile shape M.");
  static_assert((size<1>(TileShape{}) % ScaleGranularityN) == 0, "Scaling granularity N must divide tile shape N.");
  static_assert((ScaleGranularityK % size<2>(TileShape{})) == 0, "ScaleGranularityK must be a multiple of TileK.");

  static_assert(rank(SmemLayoutAtomA{}) == 2, "SmemLayoutAtom must be rank 2.");
  static_assert(rank(SmemLayoutAtomB{}) == 2, "SmemLayoutAtom must be rank 2.");
  static_assert(mute::is_base_of<mute::MP31::SQMMA::DescriptorIterator, typename TiledMma::FrgTypeA>::value &&
                mute::is_base_of<mute::MP31::SQMMA::DescriptorIterator, typename TiledMma::FrgTypeB>::value,
                "MMA atom must source both A and B operand from smem_desc for this mainloop.");
  static_assert(mute::is_same_v<GmemTiledCopyA, MP31_TME_LOAD>);
  static_assert(mute::is_same_v<GmemTiledCopyB, MP31_TME_LOAD>);

  using SmemLayoutA = decltype(tile_to_shape(
      SmemLayoutAtomA{},
      make_shape(shape<0>(TileShape{}), shape<2>(TileShape{}), Int<DispatchPolicy::Stages>{})));
  using SmemLayoutB = decltype(tile_to_shape(
      SmemLayoutAtomB{},
      make_shape(shape<1>(TileShape{}), shape<2>(TileShape{}), Int<DispatchPolicy::Stages>{})));

  static constexpr int SmemAlignmentBytes = 256;
  static constexpr uint32_t TmeTransactionBytesMK =
    mutlass::bits_to_bytes(size<0>(SmemLayoutA{}) * size<1>(SmemLayoutA{}) * static_cast<uint32_t>(sizeof_bits_v<ElementA>));
  static constexpr uint32_t TmeTransactionBytesNK =
    mutlass::bits_to_bytes(size<0>(SmemLayoutB{}) * size<1>(SmemLayoutB{}) * static_cast<uint32_t>(sizeof_bits_v<ElementB>));

  struct SharedStorage {
    mute::array_aligned<typename TiledMma::ValTypeA, mute::cosize_v<SmemLayoutA>, SmemAlignmentBytes> smem_A;
    mute::array_aligned<typename TiledMma::ValTypeB, mute::cosize_v<SmemLayoutB>, SmemAlignmentBytes> smem_B;
  };

  struct Arguments {
    ElementA const* ptr_A;
    StrideA dA;
    ElementB const* ptr_B;
    StrideB dB;
    ElementBlockScale const* ptr_scale_A;
    ElementBlockScale const* ptr_scale_B;
  };

  struct Params {
    using TME_A = decltype(make_tme_copy(
        GmemTiledCopyA{},
        make_tensor(static_cast<ElementA const*>(nullptr), repeat_like(StrideA{}, int32_t(0)), StrideA{}),
        take<0,2>(SmemLayoutA{}),
        make_shape(shape<0>(TileShape{}), shape<2>(TileShape{}))));
    using TME_B = decltype(make_tme_copy(
        GmemTiledCopyB{},
        make_tensor(static_cast<ElementB const*>(nullptr), repeat_like(StrideB{}, int32_t(0)), StrideB{}),
        take<0,2>(SmemLayoutB{}),
        make_shape(shape<1>(TileShape{}), shape<2>(TileShape{}))));
    TME_A tme_load_a;
    TME_B tme_load_b;
    ElementBlockScale const* ptr_scale_A;
    ElementBlockScale const* ptr_scale_B;
  };

  template <class ProblemShape>
  static constexpr Params
  to_underlying_arguments(ProblemShape const& problem_shape, Arguments const& args, void* workspace) {
    auto problem_shape_MNKL = append<4>(problem_shape, 1);
    auto [M,N,K,L] = problem_shape_MNKL;
    Tensor tensor_a = make_tensor(args.ptr_A, make_layout(make_shape(M,K,L), args.dA));
    Tensor tensor_b = make_tensor(args.ptr_B, make_layout(make_shape(N,K,L), args.dB));
    typename Params::TME_A tme_load_a = make_tme_copy(
        GmemTiledCopyA{}, tensor_a, take<0,2>(SmemLayoutA{}),
        make_shape(shape<0>(TileShape{}), shape<2>(TileShape{})));
    typename Params::TME_B tme_load_b = make_tme_copy(
        GmemTiledCopyB{}, tensor_b, take<0,2>(SmemLayoutB{}),
        make_shape(shape<1>(TileShape{}), shape<2>(TileShape{})));
    return {tme_load_a, tme_load_b, args.ptr_scale_A, args.ptr_scale_B};
  }

  template <class ProblemShape>
  MUTLASS_HOST_DEVICE static bool
  can_implement(ProblemShape const& problem_shape, [[maybe_unused]] Arguments const& args) {
    constexpr int tme_alignment_bits = 32;
    auto problem_shape_MNKL = append<4>(problem_shape, 1);
    auto [M,N,K,L] = problem_shape_MNKL;
    bool implementable = true;
    constexpr int min_tme_aligned_elements_A = tme_alignment_bits / mutlass::sizeof_bits<ElementA>::value;
    implementable = implementable && mutlass::detail::check_alignment<min_tme_aligned_elements_A>(mute::make_shape(M,K,L), StrideA{});
    constexpr int min_tme_aligned_elements_B = tme_alignment_bits / mutlass::sizeof_bits<ElementB>::value;
    implementable = implementable && mutlass::detail::check_alignment<min_tme_aligned_elements_B>(mute::make_shape(N,K,L), StrideB{});
    return implementable;
  }

  template <class ProblemShape_MNKL>
  MUTLASS_DEVICE auto
  load_init(ProblemShape_MNKL const& problem_shape_MNKL, Params const& mainloop_params) const {
    using X = Underscore;
    auto [M,N,K,L] = problem_shape_MNKL;
    Tensor mA_mkl = mainloop_params.tme_load_a.get_tme_tensor(make_shape(M,K,L));
    Tensor mB_nkl = mainloop_params.tme_load_b.get_tme_tensor(make_shape(N,K,L));
    auto blk_shape = TileShape{};
    auto blk_coord = make_coord(_,_,_);
    Tensor gA_mkl = local_tile(mA_mkl, blk_shape, blk_coord, Step<_1, X,_1>{});
    Tensor gB_nkl = local_tile(mB_nkl, blk_shape, blk_coord, Step< X,_1,_1>{});

    // Note: padded to tile counts along M/N to avoid OOB scale access when M or N isn't tile-aligned.
    int M_tiles = (M + size<0>(TileShape{}) - 1) / size<0>(TileShape{});
    int N_tiles = (N + size<1>(TileShape{}) - 1) / size<1>(TileShape{});
    int K_groups = (K + ScaleGranularityK - 1) / ScaleGranularityK;
    auto scaleA_shape = make_shape(M_tiles * ScaleMsPerTile, K_groups, L);
    auto scaleA_layout = make_ordered_layout(scaleA_shape, Step<_0, _1, _2>{});
    auto scaleB_shape = make_shape(N_tiles * ScaleNsPerTile, K_groups, L);
    auto scaleB_layout = make_ordered_layout(scaleB_shape, Step<_0, _1, _2>{});

    Tensor mScaleA_mkl = make_tensor(make_gmem_ptr(mainloop_params.ptr_scale_A), scaleA_layout);
    Tensor mScaleB_nkl = make_tensor(make_gmem_ptr(mainloop_params.ptr_scale_B), scaleB_layout);
    return mute::make_tuple(gA_mkl, gB_nkl, mScaleA_mkl, mScaleB_nkl);
  }

  template <class TensorA, class TensorB, class TensorScaleA, class TensorScaleB, class BlockCoord, class KTileIterator>
  MUTLASS_DEVICE void
  load(
      mute::tuple<TensorA, TensorB, TensorScaleA, TensorScaleB> const& load_inputs,
      BlockCoord const& blk_coord,
      KTileIterator k_tile_iter, int k_tile_count,
      char* shared_memory,
      Params const& mainloop_params,
      MainloopPipelineData &pipeline,
      PipelineState &smem_pipe_write) {
    using namespace mute;
    SharedStorage& storage = *reinterpret_cast<SharedStorage*>(shared_memory);
    Tensor sA = make_tensor(make_smem_ptr(storage.smem_A.data()), SmemLayoutA{});
    Tensor sB = make_tensor(make_smem_ptr(storage.smem_B.data()), SmemLayoutB{});
    auto cta_tme_a = mainloop_params.tme_load_a.get_slice(0);
    auto cta_tme_b = mainloop_params.tme_load_b.get_slice(0);
    Tensor gA_mkl = get<0>(load_inputs);
    Tensor gB_nkl = get<1>(load_inputs);
    auto [m_coord, n_coord, k_coord, l_coord] = blk_coord;
    Tensor gA = gA_mkl(_,_,m_coord,_,l_coord);
    Tensor gB = gB_nkl(_,_,n_coord,_,l_coord);
    Tensor tAgA = cta_tme_a.partition_S(gA);
    Tensor tAsA = cta_tme_a.partition_D(sA);
    Tensor tBgB = cta_tme_b.partition_S(gB);
    Tensor tBsB = cta_tme_b.partition_D(sB);
    int warp_idx = canonical_warp_idx() & 3;
    MUTLASS_PRAGMA_NO_UNROLL
    for ( ; k_tile_count > 0; --k_tile_count) {
      if (warp_idx == 0) {
        pipeline.producer_acquire(smem_pipe_write);
        uint32_t bar_id = pipeline.producer_get_barrier_id(smem_pipe_write);
        copy(mainloop_params.tme_load_a.with(bar_id), tAgA(_,_,_,*k_tile_iter), tAsA(_,_,_,smem_pipe_write.index()));
        copy(mainloop_params.tme_load_b.with(bar_id), tBgB(_,_,_,*k_tile_iter), tBsB(_,_,_,smem_pipe_write.index()));
      }
      ++smem_pipe_write;
      ++k_tile_iter;
    }
  }

  template <class TensorA, class TensorB, class TensorScaleA, class TensorScaleB, class BlockCoord, class FrgTensorC>
  MUTLASS_DEVICE void
  mma(
      mute::tuple<TensorA, TensorB, TensorScaleA, TensorScaleB> const& load_inputs,
      BlockCoord const& blk_coord,
      FrgTensorC& accum,
      int k_tile_count,
      int thread_idx,
      char* shared_memory,
      MainloopPipelineData &pipeline_data,
      MainloopPipelineSequence &pipeline_sequence,
      PipelineState &smem_pipe_read) {
    using namespace mute;
    static_assert(is_rmem<FrgTensorC>::value);
    static_assert(rank(SmemLayoutAtomA{}) == 2);
    static_assert(rank(SmemLayoutAtomB{}) == 2);
    static_assert(mute::is_void_v<SmemCopyAtomA>);
    static_assert(mute::is_void_v<SmemCopyAtomB>);

    SharedStorage& storage = *reinterpret_cast<SharedStorage*>(shared_memory);
    Tensor sA = make_tensor(make_smem_ptr(storage.smem_A.data()), SmemLayoutA{});
    Tensor sB = make_tensor(make_smem_ptr(storage.smem_B.data()), SmemLayoutB{});

    auto [m_coord, n_coord, k_coord, l_coord] = blk_coord;
    Tensor mScaleA_mkl = get<2>(load_inputs);
    Tensor mScaleB_nkl = get<3>(load_inputs);
    Tensor gScaleA = local_tile(mScaleA_mkl, make_tile(Int<ScaleMsPerTile>{}), make_coord(m_coord, _, l_coord));
    Tensor gScaleB = local_tile(mScaleB_nkl, make_tile(Int<ScaleNsPerTile>{}), make_coord(n_coord, _, l_coord));
    int const last_group_idx = size<1>(gScaleA) - 1;
    int scale_group_idx = 0;

    TiledMma tiled_mma;
    auto thread_mma = tiled_mma.get_thread_slice(thread_idx);
    auto ScaleAViewAsCLayout = Layout<
      Shape<Shape<Int<ScaleGranularityM>, Int<ScaleMsPerTile>>, mute::tuple_element_t<1, TileShape>>,
      Stride<Stride<_0, _1>, _0>>{};
    auto ScaleBViewAsCLayout = Layout<
      Shape<mute::tuple_element_t<0, TileShape>, Shape<Int<ScaleGranularityN>, Int<ScaleNsPerTile>>>,
      Stride<_0, Stride<_0, _1>>>{};

    Tensor tCgScaleAViewAsC_ = thread_mma.partition_C(gScaleA(_, 0).compose(ScaleAViewAsCLayout));
    Tensor tCgScaleBViewAsC_ = thread_mma.partition_C(gScaleB(_, 0).compose(ScaleBViewAsCLayout));
    Tensor tCrScaleAViewAsC = make_tensor_like<ElementBlockScale>(tCgScaleAViewAsC_);
    Tensor tCrScaleBViewAsC = make_tensor_like<ElementBlockScale>(tCgScaleBViewAsC_);

    Tensor tCsA = thread_mma.partition_A(sA);
    Tensor tCsB = thread_mma.partition_B(sB);
    Tensor tCrA = thread_mma.make_fragment_A(tCsA);
    Tensor tCrB = thread_mma.make_fragment_B(tCsB);

    ScalingAccumulation_Iterative accumulation(accum, ScalePromotionInterleave, size<2>(tCrA), tCrScaleAViewAsC, tCrScaleBViewAsC);

    // Prologue K-tile (tile 0)
    {
      Tensor tCgA0 = thread_mma.partition_C(gScaleA(_, 0).compose(ScaleAViewAsCLayout));
      Tensor tCgB0 = thread_mma.partition_C(gScaleB(_, 0).compose(ScaleBViewAsCLayout));
      accumulation.copyA(tCgA0, tCrScaleAViewAsC);
      accumulation.copyB(tCgB0, tCrScaleBViewAsC);

      pipeline_data.consumer_wait(smem_pipe_read);
      pipeline_sequence.wait();
      MUTLASS_PRAGMA_UNROLL
      for (int k_block = 0; k_block < size<2>(tCrA); ++k_block) {
        mute::gemm(tiled_mma, tCrA(_,_,k_block,smem_pipe_read.index()), tCrB(_,_,k_block,smem_pipe_read.index()), accumulation());
      }
      pipeline_sequence.arrive();
      warpsquad_wait();
      pipeline_data.consumer_release(smem_pipe_read);

      accumulation.advance();
      ++smem_pipe_read;
      --k_tile_count;

      if (scale_group_idx < last_group_idx) {
        ++scale_group_idx;
        Tensor tCgA = thread_mma.partition_C(gScaleA(_, scale_group_idx).compose(ScaleAViewAsCLayout));
        Tensor tCgB = thread_mma.partition_C(gScaleB(_, scale_group_idx).compose(ScaleBViewAsCLayout));
        accumulation.copyA(tCgA, tCrScaleAViewAsC);
        accumulation.copyB(tCgB, tCrScaleBViewAsC);
      }
    }

    MUTLASS_PRAGMA_NO_UNROLL
    for ( ; k_tile_count > 1; --k_tile_count) {
      if (accumulation.prepare_if_needed()) {
        if constexpr (ScaleMsPerTile == 1 && ScaleNsPerTile == 1) {
          ElementBlockScale scale_ab = tCrScaleAViewAsC(0) * tCrScaleBViewAsC(0);
          accumulation.update_iterationA(scale_ab);
          accumulation.div_if_needA();
        } else if constexpr (ScaleMsPerTile == 1 && ScaleNsPerTile > 1) {
          ElementBlockScale scale_a = tCrScaleAViewAsC(0);
          auto rscaleB_f = make_tensor_like(filter_zeros(tCrScaleBViewAsC));
          MUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < size(filter_zeros(tCrScaleBViewAsC)); ++i) {
            rscaleB_f(i) = scale_a * filter_zeros(tCrScaleBViewAsC)(i);
          }
          accumulation.update_iterationB(rscaleB_f);
          accumulation.div_if_needB();
        } else if constexpr (ScaleMsPerTile > 1 && ScaleNsPerTile == 1) {
          ElementBlockScale scale_b = tCrScaleBViewAsC(0);
          auto rscaleA_f = make_tensor_like(filter_zeros(tCrScaleAViewAsC));
          MUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < size(filter_zeros(tCrScaleAViewAsC)); ++i) {
            rscaleA_f(i) = scale_b * filter_zeros(tCrScaleAViewAsC)(i);
          }
          accumulation.update_iterationA(rscaleA_f);
          accumulation.div_if_needA();
        } else {
          accumulation.update_iterationAB(tCrScaleAViewAsC, tCrScaleBViewAsC);
          accumulation.div_if_needAB();
        }

        if (scale_group_idx < last_group_idx) {
          ++scale_group_idx;
          Tensor tCgA = thread_mma.partition_C(gScaleA(_, scale_group_idx).compose(ScaleAViewAsCLayout));
          Tensor tCgB = thread_mma.partition_C(gScaleB(_, scale_group_idx).compose(ScaleBViewAsCLayout));
          accumulation.copyA(tCgA, tCrScaleAViewAsC);
          accumulation.copyB(tCgB, tCrScaleBViewAsC);
        }
      }

      pipeline_data.consumer_wait(smem_pipe_read);
      pipeline_sequence.wait();
      MUTLASS_PRAGMA_UNROLL
      for (int k_block = 0; k_block < size<2>(tCrA); ++k_block) {
        mute::gemm(tiled_mma, tCrA(_,_,k_block,smem_pipe_read.index()), tCrB(_,_,k_block,smem_pipe_read.index()), accumulation());
      }
      pipeline_sequence.arrive();
      warpsquad_wait();
      pipeline_data.consumer_release(smem_pipe_read);

      accumulation.advance();
      ++smem_pipe_read;
    }

    if (k_tile_count == 1) {
      if (accumulation.prepare_if_needed()) {
        if constexpr (ScaleMsPerTile == 1 && ScaleNsPerTile == 1) {
          ElementBlockScale scale_ab = tCrScaleAViewAsC(0) * tCrScaleBViewAsC(0);
          accumulation.update_iterationA(scale_ab);
          accumulation.div_if_needA();
        } else if constexpr (ScaleMsPerTile == 1 && ScaleNsPerTile > 1) {
          ElementBlockScale scale_a = tCrScaleAViewAsC(0);
          auto rscaleB_f = make_tensor_like(filter_zeros(tCrScaleBViewAsC));
          MUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < size(filter_zeros(tCrScaleBViewAsC)); ++i) {
            rscaleB_f(i) = scale_a * filter_zeros(tCrScaleBViewAsC)(i);
          }
          accumulation.update_iterationB(rscaleB_f);
          accumulation.div_if_needB();
        } else if constexpr (ScaleMsPerTile > 1 && ScaleNsPerTile == 1) {
          ElementBlockScale scale_b = tCrScaleBViewAsC(0);
          auto rscaleA_f = make_tensor_like(filter_zeros(tCrScaleAViewAsC));
          MUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < size(filter_zeros(tCrScaleAViewAsC)); ++i) {
            rscaleA_f(i) = scale_b * filter_zeros(tCrScaleAViewAsC)(i);
          }
          accumulation.update_iterationA(rscaleA_f);
          accumulation.div_if_needA();
        } else {
          accumulation.update_iterationAB(tCrScaleAViewAsC, tCrScaleBViewAsC);
          accumulation.div_if_needAB();
        }
      }
      pipeline_data.consumer_wait(smem_pipe_read);
      pipeline_sequence.wait();
      MUTLASS_PRAGMA_UNROLL
      for (int k_block = 0; k_block < size<2>(tCrA); ++k_block) {
        mute::gemm(tiled_mma, tCrA(_,_,k_block,smem_pipe_read.index()), tCrB(_,_,k_block,smem_pipe_read.index()), accumulation());
      }
      pipeline_sequence.arrive();
      warpsquad_wait();
      pipeline_data.consumer_release(smem_pipe_read);

      accumulation.advance();
      ++smem_pipe_read;
    }

    // Final group multiply: tCrScale still holds S_{last}
    if constexpr (ScaleMsPerTile == 1 && ScaleNsPerTile == 1) {
      ElementBlockScale scale_ab = tCrScaleAViewAsC(0) * tCrScaleBViewAsC(0);
      accumulation.scale_residue_if_needed(scale_ab);
    } else if constexpr (ScaleMsPerTile == 1 && ScaleNsPerTile > 1) {
      ElementBlockScale scale_a = tCrScaleAViewAsC(0);
      auto rscaleB_f = make_tensor_like(filter_zeros(tCrScaleBViewAsC));
      MUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < size(filter_zeros(tCrScaleBViewAsC)); ++i) {
        rscaleB_f(i) = scale_a * filter_zeros(tCrScaleBViewAsC)(i);
      }
      accumulation.scale_residue_if_needed(rscaleB_f);
    } else if constexpr (ScaleMsPerTile > 1 && ScaleNsPerTile == 1) {
      ElementBlockScale scale_b = tCrScaleBViewAsC(0);
      auto rscaleA_f = make_tensor_like(filter_zeros(tCrScaleAViewAsC));
      MUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < size(filter_zeros(tCrScaleAViewAsC)); ++i) {
        rscaleA_f(i) = scale_b * filter_zeros(tCrScaleAViewAsC)(i);
      }
      accumulation.scale_residue_if_needed(rscaleA_f);
    } else {
      accumulation.scale_residue_if_needed(tCrScaleAViewAsC, tCrScaleBViewAsC);
    }
  }
};

} // namespace mutlass::gemm::collective
