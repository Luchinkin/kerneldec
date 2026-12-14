#include "inventory.hh"

#include "forms/families.hh"

#include <gtest/gtest.h>

#include <algorithm>
#include <ostream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace kerneldec::semantics
{
	namespace
	{
		form probe( std::string name, std::string spelling, std::string_view operands )
		{
			auto item
			    = make_form( std::move( spelling ), make_scalar( 'u', 32 ), operands );
			item.name = std::move( name );
			return item;
		}

		TEST( SpellingInventory, CountsOnlyDedicatedOpcodesAndFoldsAliases )
		{
			const probe_module shards[]{ { .stem = "aliases",
			    .forms = { probe( "alias_load", "ld.global.nc.ca.u32", "%d, [%in]" ),
			        probe( "canonical_load", "ld.global.ca.nc.u32", "%d, [%in]" ) } } };
			const auto inventory = probed_spellings( shards );
			ASSERT_TRUE( inventory ) << inventory.error();
			EXPECT_EQ(
			    inventory->gpu, std::vector<std::string>{ "ld.global.ca.nc.u32" } );
			EXPECT_TRUE( inventory->compile_only.empty() );
		}

		TEST( SpellingInventory, GpuProbeTakesPrecedenceAcrossShards )
		{
			const probe_module shards[]{
			    { .stem = "doc",
			        .forms = { probe( "doc_load", "ld.global.ca.nc.u32", "%d, [%in]" ),
			            probe( "doc_sub", "sub.u32", "%d, %a, %b" ) },
			        .doc_derived = true },
			    { .stem = "gpu",
			        .forms
			        = { probe( "gpu_load", "ld.global.nc.ca.u32", "%d, [%in]" ) } } };
			const auto inventory = probed_spellings( shards );
			ASSERT_TRUE( inventory ) << inventory.error();
			EXPECT_EQ(
			    inventory->gpu, std::vector<std::string>{ "ld.global.ca.nc.u32" } );
			EXPECT_EQ( inventory->compile_only, std::vector<std::string>{ "sub.u32" } );
		}

		TEST( SpellingInventory, FoldsIntegerModifierPositions )
		{
			constexpr std::string_view args = "%d, %a, %b";
			const probe_module shards[]{ { .stem = "integers",
			    .forms = { probe( "packed", "add.sat.s8x4", args ),
			        probe( "packed_suffix", "add.s8x4.sat", args ),
			        probe( "scalar_min", "min.s32.relu", args ),
			        probe( "packed_max", "max.s16x2.relu", args ) } } };
			const auto inventory = probed_spellings( shards );
			ASSERT_TRUE( inventory ) << inventory.error();
			EXPECT_EQ( inventory->gpu,
			    ( std::vector<std::string>{
			        "add.sat.s8x4", "max.relu.s16x2", "min.relu.s32" } ) );
		}

		TEST( SpellingInventory, PreservesAllFourBulkStores )
		{
			const probe_module shards[]{ { .stem = "bulk",
			    .forms = { probe( "generic_store", "st.bulk", "[%generic], 40, 0" ),
			        probe( "shared_store", "st.bulk.shared::cta", "[%a], 40, 0" ),
			        probe( "weak_store", "st.bulk.weak", "[%generic], 40, 0" ),
			        probe( "weak_shared", "st.bulk.weak.shared::cta",
			            "[%a], 40, 0" ) } } };
			const auto inventory = probed_spellings( shards );
			ASSERT_TRUE( inventory ) << inventory.error();
			EXPECT_EQ( inventory->gpu,
			    ( std::vector<std::string>{ "st.bulk", "st.bulk.shared::cta",
			        "st.bulk.weak", "st.bulk.weak.shared::cta" } ) );
		}

		TEST( SpellingInventory, RetainsDistinctVideoModifiers )
		{
			const probe_module shards[]{ { .stem = "video",
			    .forms = { probe( "clamped", "vshl.u32.s32.u32.clamp", "%d, %a, %b" ),
			        probe( "wrapped", "vshl.u32.s32.u32.wrap", "%d, %a, %b" ) } } };
			const auto inventory = probed_spellings( shards );
			ASSERT_TRUE( inventory ) << inventory.error();
			EXPECT_EQ( inventory->gpu,
			    ( std::vector<std::string>{
			        "vshl.u32.s32.u32.clamp", "vshl.u32.s32.u32.wrap" } ) );
		}

		TEST( SpellingInventory, FoldsTrailingConversionQualifiersWithoutSwappingTypes )
		{
			const probe_module shards[]{ { .stem = "conversion",
			    .forms = { probe( "prefix", "cvt.rn.ftz.sat.f32.f64", "%d, %raw_a" ),
			        probe( "suffix", "cvt.f32.f64.rn.ftz.sat", "%d, %raw_a" ),
			        probe( "scaled",
			            "cvt.bf16x2.e5m2x2.rn.relu.scaled::n2::ue8m0.satfinite",
			            "%d, %a, %b" ) } } };
			const auto inventory = probed_spellings( shards );
			ASSERT_TRUE( inventory ) << inventory.error();
			EXPECT_EQ( inventory->gpu,
			    ( std::vector<std::string>{ "cvt.rn.ftz.sat.f32.f64",
			        "cvt.rn.satfinite.relu.scaled::n2::ue8m0.bf16x2.e5m2x2" } ) );
		}

		TEST( SpellingInventory, FoldsWarpgroupSaturationPositions )
		{
			const std::string shape = "wgmma.mma_async.sync.aligned.m64n8k32";
			constexpr std::string_view operands
			    = "{%d, %a, %b, %c}, %raw_a, %raw_b, %condition";
			const probe_module shards[]{ { .stem = "warpgroup",
			    .forms = { probe( "prefix", shape + ".satfinite.s32.s8.u8", operands ),
			        probe( "suffix", shape + ".s32.s8.u8.satfinite", operands ) },
			    .doc_derived = true } };
			const auto inventory = probed_spellings( shards );
			ASSERT_TRUE( inventory ) << inventory.error();
			EXPECT_EQ( inventory->compile_only,
			    std::vector<std::string>{ shape + ".satfinite.s32.s8.u8" } );
		}

		TEST( SpellingInventory, IncludesNamedCallerTransferGeneratedAroundCall )
		{
			auto item = probe( "caller", "call", "callee, (arg)" );
			item.spelling = "st.param.b32";
			item.module_declarations = ".func callee(.param .b32 x) { ret; }\n";
			item.body = []( const form& value, std::ostream& output )
			{
				output << "{ .param .b32 arg; st.param.b32 [arg], %a; "
				       << value.instruction << " }\n";
			};
			probe_module shard{ .stem = "staging" };
			shard.forms.push_back( std::move( item ) );
			const auto inventory = probed_spellings( std::span( &shard, 1 ) );
			ASSERT_TRUE( inventory ) << inventory.error();
			EXPECT_EQ( inventory->gpu,
			    ( std::vector<std::string>{ "call", "st.param.b32" } ) );
		}

		TEST( SpellingInventory, CountsOnlyNamedTransfersInTheFormsOwnCallee )
		{
			auto item = probe( "caller", "call", "callee, (%memory)" );
			item.spelling = "ld.weak.param::entry.b64";
			item.module_declarations = ".func callee(.reg .b64 ptr) { .reg .b64 word; "
			                           "ld.weak.param::entry.b64 word, [ptr]; ret; }\n";
			item.body = []( const form& value, std::ostream& output )
			{ output << "mov.b64 %memory, payload; " << value.instruction << '\n'; };
			auto other = probe( "other", "sub.u32", "%d, %a, %b" );
			other.spelling = "ld.param.b32";
			other.shared_declaration
			    = ".func unrelated(.param .b32 arg) { .reg .b32 x; "
			      "ld.param.b32 x, [arg]; ret; }\n";
			other.module_declarations = ".func private_helper() { ret; }\n";
			probe_module shard{ .stem = "callee_probe" };
			shard.forms.push_back( std::move( item ) );
			shard.forms.push_back( std::move( other ) );
			const auto inventory = probed_spellings( std::span( &shard, 1 ) );
			ASSERT_TRUE( inventory ) << inventory.error();
			EXPECT_EQ( inventory->gpu,
			    ( std::vector<std::string>{
			        "call", "ld.weak.param::entry.b64", "sub.u32" } ) );
		}

		TEST( SpellingInventory, NamesUnparseableShard )
		{
			const probe_module shards[]{ { .stem = "broken_shard",
			    .forms = { probe( "broken", "sub.u32", "%d, %a, %undeclared" ) } } };
			const auto inventory = probed_spellings( shards );
			ASSERT_FALSE( inventory );
			EXPECT_TRUE( inventory.error().contains( "broken_shard" ) );
		}

		TEST( SpellingInventory, ReportsOnlyAcceptedSingleSlotChanges )
		{
			const auto missing
			    = unprobed_memory_neighbors( { .gpu = { "ld.global.ca.u32" } } );
			EXPECT_TRUE( std::ranges::contains( missing, "ld.global.cg.u32" ) );
			EXPECT_TRUE( std::ranges::contains( missing, "ld.global.u32" ) );
			EXPECT_TRUE( std::ranges::contains( missing, "ld.global.ca.f32" ) );
			EXPECT_FALSE( std::ranges::contains( missing, "ld.global.wb.u32" ) );
			EXPECT_FALSE(
			    std::ranges::contains( missing, "ld.global.ca.L1::evict_last.u32" ) );
			EXPECT_FALSE( std::ranges::contains( missing, "ld.global.cg.s32" ) );
		}

		TEST( SpellingInventory, PreservesVectorAndPolicyOperandsAcrossBothProbeSets )
		{
			const auto missing = unprobed_memory_neighbors(
			    { .gpu = { "st.global.wb.L2::cache_hint.v2.u32" },
			        .compile_only = { "st.global.cg.L2::cache_hint.v2.u32" } } );
			EXPECT_EQ(
			    std::ranges::count( missing, "st.global.cs.L2::cache_hint.v2.u32" ),
			    1 );
			EXPECT_TRUE( std::ranges::contains(
			    missing, "st.global.cg.L2::cache_hint.v2.s32" ) );
			EXPECT_FALSE( std::ranges::contains(
			    missing, "st.global.cg.L2::cache_hint.v2.u32" ) );
		}
	}
}
