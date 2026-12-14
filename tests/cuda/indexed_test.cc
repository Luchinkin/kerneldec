#include <kerneldec/cuda/emit.hh>
#include <kerneldec/ptx/lift.hh>
#include <kerneldec/ptx/module.hh>

#include "cuda/structure/indexed.hh"

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

namespace kerneldec::cuda
{
	namespace
	{
		using namespace ir;

		struct kernel_builder
		{
			ir::kernel body;

			ir::expression_id append(
			    ir::width type, ir::expression_operation operation )
			{
				const ir::expression_id id{
				    static_cast<std::uint32_t>( body.expressions.size() ) };
				body.expressions.push_back( { type, std::move( operation ) } );
				return id;
			}
		};

		struct wide_product
		{
			kernel_builder kernel;
			ir::expression_id base;
			ir::expression_id index;
			ir::expression_id address;
		};

		wide_product zero_extended_product()
		{
			wide_product result;
			result.kernel.body.variables = { ir::width::b64, ir::width::b32 };
			result.base
			    = result.kernel.append( ir::width::b64, ir::variable_read{ { 0 } } );
			result.index
			    = result.kernel.append( ir::width::b32, ir::variable_read{ { 1 } } );
			const auto wide = result.kernel.append(
			    ir::width::b64, ir::zero_extend{ result.index } );
			const auto scale
			    = result.kernel.append( ir::width::b64, ir::constant{ 4 } );
			const auto scaled
			    = result.kernel.append( ir::width::b64, ir::multiply{ wide, scale } );
			result.address = result.kernel.append(
			    ir::width::b64, ir::add{ result.base, scaled } );
			return result;
		}

		std::string readable( std::string_view registers, std::string_view body )
		{
			const auto text
			    = ".version 9.5\n.target sm_80\n.address_size 64\n"
			      ".visible .entry kernel(.param .u64 out, .param .u32 n)\n{\n"
			    + std::string( registers ) + std::string( body ) + "}\n";
			const auto parsed = ptx::parse_module( text );
			if ( !parsed )
			{
				ADD_FAILURE() << parsed.error().message;
				return {};
			}
			const auto lifted = ptx::lift( *parsed );
			if ( !lifted )
			{
				ADD_FAILURE() << lifted.error().message;
				return {};
			}
			const auto output = emit_cuda( *lifted, { .readable = true } );
			if ( !output )
			{
				ADD_FAILURE() << output.error().message;
				return {};
			}
			return *output;
		}

		TEST( IndexedAccess, RecognizesZeroExtendedWideProduct )
		{
			const auto input = zero_extended_product();
			const std::array<std::optional<ir::expression_id>, 6> reads{};
			const std::array<std::optional<ir::expression_id>, 2> variables{};
			const auto access = structure::indexed(
			    input.kernel.body, reads, variables, input.address, ir::width::b32 );
			ASSERT_TRUE( access );
			EXPECT_EQ( access->base, input.base );
			// The helper's std::uint64_t parameter performs the same zero extension.
			EXPECT_EQ( access->index, input.index );
		}

		TEST( IndexedAccess, RecognizesCommutedSumAndProduct )
		{
			kernel_builder kernel;
			kernel.body.variables = { ir::width::b64, ir::width::b32 };
			const auto base
			    = kernel.append( ir::width::b64, ir::variable_read{ { 0 } } );
			const auto index
			    = kernel.append( ir::width::b32, ir::variable_read{ { 1 } } );
			const auto wide = kernel.append( ir::width::b64, ir::zero_extend{ index } );
			const auto scale = kernel.append( ir::width::b64, ir::constant{ 4 } );
			const auto scaled
			    = kernel.append( ir::width::b64, ir::multiply{ scale, wide } );
			const auto address
			    = kernel.append( ir::width::b64, ir::add{ scaled, base } );
			const std::array<std::optional<ir::expression_id>, 6> reads{};
			const std::array<std::optional<ir::expression_id>, 2> variables{};
			const auto access = structure::indexed(
			    kernel.body, reads, variables, address, ir::width::b32 );
			ASSERT_TRUE( access );
			EXPECT_EQ( access->base, base );
			EXPECT_EQ( access->index, index );
		}

		TEST( IndexedAccess, RetainsSignedExtension )
		{
			kernel_builder kernel;
			kernel.body.variables = { ir::width::b64, ir::width::b32 };
			const auto base
			    = kernel.append( ir::width::b64, ir::variable_read{ { 0 } } );
			const auto index
			    = kernel.append( ir::width::b32, ir::variable_read{ { 1 } } );
			const auto wide = kernel.append( ir::width::b64, ir::sign_extend{ index } );
			const auto scale = kernel.append( ir::width::b64, ir::constant{ 4 } );
			const auto scaled
			    = kernel.append( ir::width::b64, ir::multiply{ wide, scale } );
			const auto address
			    = kernel.append( ir::width::b64, ir::add{ base, scaled } );
			const std::array<std::optional<ir::expression_id>, 6> reads{};
			const std::array<std::optional<ir::expression_id>, 2> variables{};
			const auto access = structure::indexed(
			    kernel.body, reads, variables, address, ir::width::b32 );
			ASSERT_TRUE( access );
			EXPECT_EQ( access->base, base );
			EXPECT_EQ( access->index, wide );
		}

		TEST( IndexedAccess, RecognizesShiftByElementSize )
		{
			kernel_builder kernel;
			kernel.body.variables = { ir::width::b64, ir::width::b32 };
			const auto base
			    = kernel.append( ir::width::b64, ir::variable_read{ { 0 } } );
			const auto index
			    = kernel.append( ir::width::b32, ir::variable_read{ { 1 } } );
			const auto wide = kernel.append( ir::width::b64, ir::zero_extend{ index } );
			const auto amount = kernel.append( ir::width::b64, ir::constant{ 3 } );
			const auto scaled
			    = kernel.append( ir::width::b64, ir::shift_left{ wide, amount } );
			const auto address
			    = kernel.append( ir::width::b64, ir::add{ base, scaled } );
			const std::array<std::optional<ir::expression_id>, 6> reads{};
			const std::array<std::optional<ir::expression_id>, 2> variables{};
			const auto access = structure::indexed(
			    kernel.body, reads, variables, address, ir::width::b64 );
			ASSERT_TRUE( access );
			EXPECT_EQ( access->base, base );
			EXPECT_EQ( access->index, index );
		}

		TEST( IndexedAccess, RejectsWrongScale )
		{
			const auto input = zero_extended_product();
			const std::array<std::optional<ir::expression_id>, 6> reads{};
			const std::array<std::optional<ir::expression_id>, 2> variables{};
			EXPECT_FALSE( structure::indexed(
			    input.kernel.body, reads, variables, input.address, ir::width::b64 ) );
		}

		TEST( IndexedAccess, RejectsAmbiguousProductSides )
		{
			kernel_builder kernel;
			kernel.body.variables = { ir::width::b64, ir::width::b64, ir::width::b64 };
			const auto base
			    = kernel.append( ir::width::b64, ir::variable_read{ { 0 } } );
			const auto left
			    = kernel.append( ir::width::b64, ir::variable_read{ { 1 } } );
			const auto right
			    = kernel.append( ir::width::b64, ir::variable_read{ { 2 } } );
			const auto scaled
			    = kernel.append( ir::width::b64, ir::multiply{ left, right } );
			const auto address
			    = kernel.append( ir::width::b64, ir::add{ base, scaled } );
			const std::array<std::optional<ir::expression_id>, 5> reads{};
			const std::array<std::optional<ir::expression_id>, 3> variables{};
			EXPECT_FALSE( structure::indexed(
			    kernel.body, reads, variables, address, ir::width::b32 ) );
		}

		TEST( IndexedAccess, RejectsTwoElementScaledSides )
		{
			kernel_builder kernel;
			kernel.body.variables = { ir::width::b64, ir::width::b32, ir::width::b32 };
			const auto second
			    = kernel.append( ir::width::b32, ir::variable_read{ { 1 } } );
			const auto third
			    = kernel.append( ir::width::b32, ir::variable_read{ { 2 } } );
			const auto scale = kernel.append( ir::width::b64, ir::constant{ 4 } );
			const auto first_wide
			    = kernel.append( ir::width::b64, ir::zero_extend{ second } );
			const auto second_wide
			    = kernel.append( ir::width::b64, ir::zero_extend{ third } );
			const auto first_scaled
			    = kernel.append( ir::width::b64, ir::multiply{ first_wide, scale } );
			const auto second_scaled
			    = kernel.append( ir::width::b64, ir::multiply{ second_wide, scale } );
			const auto address = kernel.append(
			    ir::width::b64, ir::add{ first_scaled, second_scaled } );
			const std::array<std::optional<ir::expression_id>, 10> reads{};
			const std::array<std::optional<ir::expression_id>, 3> variables{};
			EXPECT_FALSE( structure::indexed(
			    kernel.body, reads, variables, address, ir::width::b32 ) );
		}

		TEST( IndexedAccess, RejectsWrappedNarrowProduct )
		{
			kernel_builder kernel;
			kernel.body.variables = { ir::width::b64, ir::width::b32 };
			const auto base
			    = kernel.append( ir::width::b64, ir::variable_read{ { 0 } } );
			const auto index
			    = kernel.append( ir::width::b32, ir::variable_read{ { 1 } } );
			const auto scale = kernel.append( ir::width::b32, ir::constant{ 4 } );
			const auto wrapped
			    = kernel.append( ir::width::b32, ir::multiply{ index, scale } );
			const auto wide
			    = kernel.append( ir::width::b64, ir::zero_extend{ wrapped } );
			const auto address = kernel.append( ir::width::b64, ir::add{ base, wide } );
			const std::array<std::optional<ir::expression_id>, 6> reads{};
			const std::array<std::optional<ir::expression_id>, 2> variables{};
			// Scaling after widening would lose 32-bit wraparound.
			EXPECT_FALSE( structure::indexed(
			    kernel.body, reads, variables, address, ir::width::b32 ) );
		}

		TEST( IndexedAccess, FollowsOnlyActiveSubstitutions )
		{
			const auto input = zero_extended_product();
			kernel_builder kernel;
			kernel.body.variables = input.kernel.body.variables;
			kernel.body.expressions = input.kernel.body.expressions;
			const auto address
			    = kernel.append( ir::width::b64, ir::variable_read{ { 2 } } );
			EXPECT_FALSE(
			    structure::indexed( kernel.body, {}, {}, address, ir::width::b32 ) );

			std::array<std::optional<ir::expression_id>, 7> reads{};
			reads[ address.index ] = input.address;
			const std::array<std::optional<ir::expression_id>, 3> variables{};
			const auto folded = structure::indexed(
			    kernel.body, reads, variables, address, ir::width::b32 );
			ASSERT_TRUE( folded );
			EXPECT_EQ( folded->base, input.base );
			EXPECT_EQ( folded->index, input.index );

			std::array<std::optional<ir::expression_id>, 3> replaced{};
			replaced[ 2 ] = input.address;
			const auto propagated = structure::indexed(
			    kernel.body, {}, replaced, address, ir::width::b32 );
			ASSERT_TRUE( propagated );
			EXPECT_EQ( propagated->base, input.base );
			EXPECT_EQ( propagated->index, input.index );
		}

		TEST( IndexedAccess, FollowsASubstitutedIndexTerm )
		{
			kernel_builder kernel;
			kernel.body.variables = { ir::width::b64, ir::width::b32, ir::width::b64 };
			const auto base
			    = kernel.append( ir::width::b64, ir::variable_read{ { 0 } } );
			const auto index
			    = kernel.append( ir::width::b32, ir::variable_read{ { 1 } } );
			const auto wide = kernel.append( ir::width::b64, ir::zero_extend{ index } );
			const auto scale = kernel.append( ir::width::b64, ir::constant{ 4 } );
			const auto scaled
			    = kernel.append( ir::width::b64, ir::multiply{ wide, scale } );
			const auto term
			    = kernel.append( ir::width::b64, ir::variable_read{ { 2 } } );
			const auto address = kernel.append( ir::width::b64, ir::add{ base, term } );
			const std::array<std::optional<ir::expression_id>, 7> plain{};
			const std::array<std::optional<ir::expression_id>, 3> variables{};
			EXPECT_FALSE( structure::indexed(
			    kernel.body, plain, variables, address, ir::width::b32 ) );

			std::array<std::optional<ir::expression_id>, 7> reads{};
			reads[ term.index ] = scaled;
			const auto access = structure::indexed(
			    kernel.body, reads, variables, address, ir::width::b32 );
			ASSERT_TRUE( access );
			EXPECT_EQ( access->base, base );
			EXPECT_EQ( access->index, index );
		}

		TEST( IndexedAccess, RejectsWidthsWithoutElementBytes )
		{
			const auto input = zero_extended_product();
			const std::array<std::optional<ir::expression_id>, 6> reads{};
			const std::array<std::optional<ir::expression_id>, 2> variables{};
			EXPECT_FALSE( structure::indexed(
			    input.kernel.body, reads, variables, input.address, ir::width::b1 ) );
		}

		TEST( IndexedAccess, EmitsGlobalArrayLoadAndStore )
		{
			const auto output = readable( ".reg .b32 %r<4>;\n.reg .b64 %rd<6>;\n",
			    "ld.param.u64 %rd1, [out];\nld.param.u32 %r1, [n];\n"
			    "mul.wide.u32 %rd2, %r1, 4;\nadd.s64 %rd3, %rd1, %rd2;\n"
			    "ld.global.u32 %r2, [%rd3];\nadd.u32 %r3, %r2, 1;\n"
			    "mul.wide.u32 %rd4, %r1, 4;\nadd.s64 %rd5, %rd1, %rd4;\n"
			    "st.global.u32 [%rd5], %r3;\nret;\n" );
			EXPECT_TRUE(
			    output.contains( "kd_global_array<std::uint32_t>{kd_p0}[kd_p1]" ) )
			    << output;
			EXPECT_TRUE( output.contains(
			    "kd_global_array<std::uint32_t>{kd_p0}.store(kd_p1, " ) )
			    << output;
		}

		TEST( IndexedAccess, RecognizesAWideMultiplyAdd )
		{
			const auto output = readable( ".reg .b32 %r<3>;\n.reg .b64 %rd<3>;\n",
			    "ld.param.u64 %rd1, [out];\nld.param.u32 %r1, [n];\n"
			    "mad.wide.u32 %rd2, %r1, 4, %rd1;\n"
			    "ld.global.u32 %r2, [%rd2];\nst.global.u32 [%rd1], %r2;\n"
			    "ret;\n" );
			EXPECT_TRUE(
			    output.contains( "kd_global_array<std::uint32_t>{kd_p0}[kd_p1]" ) )
			    << output;
		}

		TEST( IndexedAccess, KeepsASignedIndexExplicit )
		{
			const auto output = readable( ".reg .b32 %r<3>;\n.reg .b64 %rd<4>;\n",
			    "ld.param.u64 %rd1, [out];\nld.param.u32 %r1, [n];\n"
			    "mul.wide.s32 %rd2, %r1, 4;\nadd.s64 %rd3, %rd1, %rd2;\n"
			    "ld.global.u32 %r2, [%rd3];\nst.global.u32 [%rd1], %r2;\n"
			    "ret;\n" );
			EXPECT_TRUE( output.contains(
			    "kd_global_array<std::uint32_t>{kd_p0}["
			    "static_cast<std::uint64_t>(static_cast<std::int32_t>(kd_p1))]" ) )
			    << output;
		}

		TEST( IndexedAccess, EmitsNativeFloatingArrayAccess )
		{
			const auto output = readable( ".reg .f32 %f<3>;\n.reg .b32 %r<2>;\n"
			                              ".reg .b64 %rd<6>;\n",
			    "ld.param.u64 %rd1, [out];\nld.param.u32 %r1, [n];\n"
			    "mul.wide.u32 %rd2, %r1, 4;\nadd.s64 %rd3, %rd1, %rd2;\n"
			    "ld.global.f32 %f1, [%rd3];\nadd.f32 %f2, %f1, 0f3F800000;\n"
			    "mul.wide.u32 %rd4, %r1, 4;\nadd.s64 %rd5, %rd1, %rd4;\n"
			    "st.global.f32 [%rd5], %f2;\nret;\n" );
			EXPECT_TRUE( output.contains( "kd_global_array<float>{kd_p0}[kd_p1]" ) )
			    << output;
			EXPECT_TRUE(
			    output.contains( "kd_global_array<float>{kd_p0}.store(kd_p1, " ) )
			    << output;
		}

		TEST( IndexedAccess, EmitsGenericArrayAccess )
		{
			const auto output = readable( ".reg .b32 %r<3>;\n.reg .b64 %rd<6>;\n",
			    "ld.param.u64 %rd1, [out];\nld.param.u32 %r1, [n];\n"
			    "mul.wide.u32 %rd2, %r1, 4;\nadd.s64 %rd3, %rd1, %rd2;\n"
			    "ld.u32 %r2, [%rd3];\nadd.u32 %r2, %r2, 1;\n"
			    "mul.wide.u32 %rd4, %r1, 4;\nadd.s64 %rd5, %rd1, %rd4;\n"
			    "st.u32 [%rd5], %r2;\nret;\n" );
			EXPECT_TRUE(
			    output.contains( "kd_generic_array<std::uint32_t>{kd_p0}[kd_p1]" ) )
			    << output;
			EXPECT_TRUE( output.contains(
			    "kd_generic_array<std::uint32_t>{kd_p0}.store(kd_p1, " ) )
			    << output;
		}

		TEST( IndexedAccess, KeepsPointerSpellingForWrongScale )
		{
			const auto output = readable( ".reg .b32 %r<3>;\n.reg .b64 %rd<4>;\n",
			    "ld.param.u64 %rd1, [out];\nld.param.u32 %r1, [n];\n"
			    "mul.wide.u32 %rd2, %r1, 8;\nadd.s64 %rd3, %rd1, %rd2;\n"
			    "ld.global.u32 %r2, [%rd3];\nst.global.u32 [%rd1], %r2;\n"
			    "ret;\n" );
			EXPECT_FALSE( output.contains( "kd_global_array" ) ) << output;
			EXPECT_TRUE( output.contains(
			    "*static_cast<const std::uint32_t*>(__cvta_global_to_generic(" ) )
			    << output;
		}

		TEST( IndexedAccess, KeepsPointerSpellingForWrappedNarrowProduct )
		{
			const auto output = readable( ".reg .b32 %r<3>;\n.reg .b64 %rd<4>;\n",
			    "ld.param.u64 %rd1, [out];\nld.param.u32 %r1, [n];\n"
			    "mul.lo.u32 %r2, %r1, 4;\ncvt.u64.u32 %rd2, %r2;\n"
			    "add.s64 %rd3, %rd1, %rd2;\nld.global.u32 %r2, [%rd3];\n"
			    "st.global.u32 [%rd1], %r2;\nret;\n" );
			EXPECT_FALSE( output.contains( "kd_global_array" ) ) << output;
			EXPECT_TRUE( output.contains(
			    "*static_cast<const std::uint32_t*>(__cvta_global_to_generic(" ) )
			    << output;
		}

		TEST( IndexedAccess, KeepsHintedAccessesOnTheirHintedPath )
		{
			const auto output = readable( ".reg .b32 %r<3>;\n.reg .b64 %rd<4>;\n",
			    "ld.param.u64 %rd1, [out];\nld.param.u32 %r1, [n];\n"
			    "mul.wide.u32 %rd2, %r1, 4;\nadd.s64 %rd3, %rd1, %rd2;\n"
			    "ld.global.L1::evict_first.u32 %r2, [%rd3];\n"
			    "st.global.u32 [%rd1], %r2;\nret;\n" );
			EXPECT_FALSE( output.contains( "kd_global_array" ) ) << output;
			EXPECT_TRUE( output.contains( "cuda::ptx::ld_L1_evict_first(" ) ) << output;
		}

		TEST( IndexedAccess, LeavesFlatOutputOnItsBitPaths )
		{
			const auto text
			    = ".version 9.5\n.target sm_80\n.address_size 64\n"
			      ".visible .entry kernel(.param .u64 out, .param .u32 n)\n{\n"
			      ".reg .b32 %r<3>;\n.reg .b64 %rd<4>;\n"
			      "ld.param.u64 %rd1, [out];\nld.param.u32 %r1, [n];\n"
			      "mul.wide.u32 %rd2, %r1, 4;\nadd.s64 %rd3, %rd1, %rd2;\n"
			      "ld.global.u32 %r2, [%rd3];\nst.global.u32 [%rd1], %r2;\n"
			      "ret;\n}\n";
			const auto parsed = ptx::parse_module( text );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			const auto lifted = ptx::lift( *parsed );
			ASSERT_TRUE( lifted ) << lifted.error().message;
			const auto flat = emit_cuda( *lifted, { .readable = false } );
			ASSERT_TRUE( flat ) << flat.error().message;
			EXPECT_FALSE( flat->contains( "kd_global_array" ) ) << *flat;
			EXPECT_TRUE( flat->contains(
			    "*static_cast<const std::uint32_t*>(__cvta_global_to_generic(" ) )
			    << *flat;
		}
	}
}
