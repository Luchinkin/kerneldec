#include <kerneldec/cuda/emit.hh>
#include <kerneldec/ptx/lift.hh>
#include <kerneldec/ptx/module.hh>

#include "cuda/structure/parameters.hh"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace kerneldec::cuda
{
	namespace
	{
		using namespace ir;

		ir::parameter aggregate( std::uint32_t size, std::uint32_t alignment )
		{
			return { ir::width::b8, size, alignment };
		}

		ir::expression observed(
		    std::uint32_t parameter, ir::width type, std::uint32_t offset )
		{
			return { type, ir::parameter_load{ { parameter }, offset } };
		}

		ir::module kernel_module(
		    std::vector<ir::parameter> parameters, std::vector<ir::expression> expressions )
		{
			ir::kernel entry;
			entry.name = "kernel";
			entry.parameters = std::move( parameters );
			entry.expressions = std::move( expressions );
			ir::module result;
			result.kernels.push_back( std::move( entry ) );
			return result;
		}

		std::vector<structure::parameter_field> fields_of(
		    const structure::parameter_layouts& layouts, std::uint32_t size,
		    std::uint32_t alignment )
		{
			const auto found = layouts.find( { size, alignment } );
			EXPECT_NE( found, layouts.end() );
			return found == layouts.end() ? std::vector<structure::parameter_field>{}
			                              : found->second;
		}

		std::size_t occurrences( std::string_view text, std::string_view needle )
		{
			std::size_t count = 0;
			for ( auto at = text.find( needle ); at != std::string_view::npos;
			    at = text.find( needle, at + needle.size() ) )
			{
				++count;
			}
			return count;
		}

		void expect_contains( std::string_view output, std::string_view expected )
		{
			EXPECT_NE( output.find( expected ), std::string_view::npos )
			    << expected << "\nin:\n"
			    << output;
		}

		std::string emit_text( std::string_view declarations, bool readable )
		{
			const auto text = ".version 9.5\n.target sm_80\n.address_size 64\n"
			    + std::string( declarations );
			const auto parsed = ptx::parse_module( text );
			EXPECT_TRUE( parsed ) << parsed.error().message;
			if ( !parsed )
			{
				return {};
			}
			const auto lifted = ptx::lift( *parsed );
			EXPECT_TRUE( lifted ) << lifted.error().message;
			if ( !lifted )
			{
				return {};
			}
			const auto output = emit_cuda( *lifted, { .readable = readable } );
			EXPECT_TRUE( output ) << output.error().message;
			return output ? *output : std::string();
		}

		constexpr std::string_view dense_kernel
		    = ".visible .entry kernel(.param .align 4 .b8 in[12], .param .u64 out)\n"
		      "{\n"
		      ".reg .b32 %r<4>;\n.reg .b64 %rd<2>;\n"
		      "ld.param.u64 %rd1, [out];\n"
		      "ld.param.u32 %r1, [in];\n"
		      "ld.param.u32 %r2, [in+4];\n"
		      "ld.param.u32 %r3, [in+8];\n"
		      "add.u32 %r1, %r1, %r2;\n"
		      "add.u32 %r1, %r1, %r3;\n"
		      "st.global.u32 [%rd1], %r1;\n"
		      "ret;\n"
		      "}\n";

		TEST( ParameterLayouts, RecoversDenseHomogeneousFields )
		{
			const auto input = kernel_module( { aggregate( 12, 4 ) },
			    { observed( 0, ir::width::b32, 0 ), observed( 0, ir::width::b32, 4 ),
			        observed( 0, ir::width::b32, 8 ) } );
			const auto layouts = structure::recover_parameters( input );
			ASSERT_EQ( layouts.size(), 1u );
			const std::vector<structure::parameter_field> expected{
			    { 0, ir::width::b32 }, { 4, ir::width::b32 }, { 8, ir::width::b32 } };
			EXPECT_EQ( fields_of( layouts, 12, 4 ), expected );
		}

		TEST( ParameterLayouts, KeepsExplicitGapsBetweenFields )
		{
			const auto input = kernel_module( { aggregate( 16, 4 ) },
			    { observed( 0, ir::width::b32, 0 ),
			        observed( 0, ir::width::b32, 8 ) } );
			const auto layouts = structure::recover_parameters( input );
			const std::vector<structure::parameter_field> expected{
			    { 0, ir::width::b32 }, { 8, ir::width::b32 } };
			EXPECT_EQ( fields_of( layouts, 16, 4 ), expected );
		}

		TEST( ParameterLayouts, RecoversByteFields )
		{
			const auto input = kernel_module( { aggregate( 4, 4 ) },
			    { observed( 0, ir::width::b8, 0 ), observed( 0, ir::width::b8, 3 ) } );
			const auto layouts = structure::recover_parameters( input );
			const std::vector<structure::parameter_field> expected{
			    { 0, ir::width::b8 }, { 3, ir::width::b8 } };
			EXPECT_EQ( fields_of( layouts, 4, 4 ), expected );
		}

		TEST( ParameterLayouts, RequiresTwoObservedFields )
		{
			const auto input = kernel_module(
			    { aggregate( 8, 4 ) }, { observed( 0, ir::width::b32, 4 ) } );
			EXPECT_TRUE( structure::recover_parameters( input ).empty() );
		}

		TEST( ParameterLayouts, RejectsOverlappingFields )
		{
			const auto input = kernel_module( { aggregate( 16, 8 ) },
			    { observed( 0, ir::width::b64, 0 ),
			        observed( 0, ir::width::b32, 4 ) } );
			EXPECT_TRUE( structure::recover_parameters( input ).empty() );
		}

		TEST( ParameterLayouts, RejectsMixedWidthsAtOneOffset )
		{
			const auto input = kernel_module( { aggregate( 16, 8 ) },
			    { observed( 0, ir::width::b64, 0 ),
			        observed( 0, ir::width::b32, 0 ) } );
			EXPECT_TRUE( structure::recover_parameters( input ).empty() );
		}

		TEST( ParameterLayouts, RejectsUnalignedFields )
		{
			const auto input = kernel_module( { aggregate( 12, 4 ) },
			    { observed( 0, ir::width::b32, 0 ),
			        observed( 0, ir::width::b32, 2 ) } );
			EXPECT_TRUE( structure::recover_parameters( input ).empty() );
		}

		TEST( ParameterLayouts, RejectsUnsupportedFieldWidths )
		{
			const auto predicate = kernel_module( { aggregate( 8, 4 ) },
			    { observed( 0, ir::width::b1, 0 ), observed( 0, ir::width::b8, 1 ) } );
			EXPECT_TRUE( structure::recover_parameters( predicate ).empty() );
			const auto wide = kernel_module( { aggregate( 32, 16 ) },
			    { observed( 0, ir::width::b128, 0 ),
			        observed( 0, ir::width::b64, 16 ) } );
			EXPECT_TRUE( structure::recover_parameters( wide ).empty() );
		}

		TEST( ParameterLayouts, RejectsInsufficientAggregateAlignment )
		{
			const auto input = kernel_module( { aggregate( 16, 1 ) },
			    { observed( 0, ir::width::b32, 0 ),
			        observed( 0, ir::width::b32, 4 ) } );
			EXPECT_TRUE( structure::recover_parameters( input ).empty() );
		}

		TEST( ParameterLayouts, RejectsOutOfRangeFields )
		{
			const auto input = kernel_module( { aggregate( 12, 4 ) },
			    { observed( 0, ir::width::b32, 8 ),
			        observed( 0, ir::width::b32, 12 ) } );
			EXPECT_TRUE( structure::recover_parameters( input ).empty() );
		}

		TEST( ParameterLayouts, RejectsAddressTakenParameters )
		{
			auto input = kernel_module( { aggregate( 12, 4 ) },
			    { observed( 0, ir::width::b32, 0 ),
			        observed( 0, ir::width::b32, 4 ) } );
			input.kernels.front().expressions.push_back(
			    { ir::width::b64, ir::parameter_address{ { 0 } } } );
			EXPECT_TRUE( structure::recover_parameters( input ).empty() );
		}

		TEST( ParameterLayouts, RejectsGridConstantParameters )
		{
			ir::module input;
			ir::kernel entry;
			entry.name = "kernel";
			auto formal = aggregate( 12, 4 );
			formal.grid_constant = true;
			entry.parameters.push_back( formal );
			entry.expressions = {
			    observed( 0, ir::width::b32, 0 ), observed( 0, ir::width::b32, 4 ) };
			input.kernels.push_back( std::move( entry ) );
			EXPECT_TRUE( structure::recover_parameters( input ).empty() );
		}

		TEST( ParameterLayouts, MergesCompatibleSubsetReads )
		{
			const auto input = kernel_module(
			    { aggregate( 12, 4 ), aggregate( 12, 4 ) },
			    { observed( 0, ir::width::b32, 0 ), observed( 0, ir::width::b32, 4 ),
			        observed( 1, ir::width::b32, 0 ), observed( 1, ir::width::b32, 4 ),
			        observed( 1, ir::width::b32, 8 ) } );
			const auto layouts = structure::recover_parameters( input );
			const std::vector<structure::parameter_field> expected{
			    { 0, ir::width::b32 }, { 4, ir::width::b32 }, { 8, ir::width::b32 } };
			EXPECT_EQ( fields_of( layouts, 12, 4 ), expected );
		}

		TEST( ParameterLayouts, RejectsDisjointUnions )
		{
			const auto input = kernel_module(
			    { aggregate( 16, 4 ), aggregate( 16, 4 ) },
			    { observed( 0, ir::width::b32, 0 ), observed( 0, ir::width::b32, 4 ),
			        observed( 1, ir::width::b32, 8 ),
			        observed( 1, ir::width::b32, 12 ) } );
			EXPECT_TRUE( structure::recover_parameters( input ).empty() );
		}

		TEST( ParameterLayouts, RejectsIncompatibleSharedFootprints )
		{
			const auto input = kernel_module(
			    { aggregate( 16, 8 ), aggregate( 16, 8 ) },
			    { observed( 0, ir::width::b32, 0 ), observed( 0, ir::width::b32, 4 ),
			        observed( 1, ir::width::b64, 0 ),
			        observed( 1, ir::width::b32, 8 ) } );
			EXPECT_TRUE( structure::recover_parameters( input ).empty() );
		}

		TEST( ParameterLayouts, KeepsFootprintsExternalArraysReuse )
		{
			auto input = kernel_module( { aggregate( 12, 4 ) },
			    { observed( 0, ir::width::b32, 0 ), observed( 0, ir::width::b32, 4 ),
			        observed( 0, ir::width::b32, 8 ) } );
			ir::kernel external;
			external.name = "copy_bytes";
			external.external = true;
			ir::external_signature abi;
			abi.parameters.push_back( aggregate( 12, 4 ) );
			external.external_abi = abi;
			input.functions.push_back( std::move( external ) );
			EXPECT_TRUE( structure::recover_parameters( input ).empty() );
		}

		TEST( ParameterLayouts, RejectsUnwitnessedUnionAcrossKernels )
		{
			auto input = kernel_module( { aggregate( 12, 4 ) },
			    { observed( 0, ir::width::b32, 0 ),
			        observed( 0, ir::width::b32, 4 ) } );
			auto other = kernel_module( { aggregate( 12, 4 ) },
			    { observed( 0, ir::width::b32, 0 ),
			        observed( 0, ir::width::b32, 8 ) } );
			other.kernels.front().name = "other";
			input.kernels.push_back( std::move( other.kernels.front() ) );
			EXPECT_TRUE( structure::recover_parameters( input ).empty() );
		}

		TEST( ParameterLayouts, RecoversOneLayoutForRepeatedFootprints )
		{
			auto input = kernel_module( { aggregate( 12, 4 ) },
			    { observed( 0, ir::width::b32, 0 ), observed( 0, ir::width::b32, 4 ),
			        observed( 0, ir::width::b32, 8 ) } );
			auto second = input.kernels.front();
			second.name = "other";
			input.kernels.push_back( std::move( second ) );
			const auto layouts = structure::recover_parameters( input );
			ASSERT_EQ( layouts.size(), 1u );
			EXPECT_EQ( layouts.at( { 12, 4 } ).size(), 3u );
		}

		TEST( ParameterLayouts, RejectsFootprintsNoStructCanSpell )
		{
			const auto input = kernel_module( { aggregate( 12, 8 ) },
			    { observed( 0, ir::width::b32, 0 ),
			        observed( 0, ir::width::b32, 4 ) } );
			EXPECT_TRUE( structure::recover_parameters( input ).empty() );
		}

		TEST( ParameterLayouts, IgnoresDeviceFunctionParameters )
		{
			ir::module input;
			ir::kernel function;
			function.name = "helper";
			function.parameters = { aggregate( 12, 4 ) };
			function.expressions = {
			    observed( 0, ir::width::b32, 0 ), observed( 0, ir::width::b32, 4 ) };
			input.functions.push_back( std::move( function ) );
			EXPECT_TRUE( structure::recover_parameters( input ).empty() );
		}

		TEST( ParameterLayouts, EmitsDirectFieldReadsForDenseAggregates )
		{
			const auto output = emit_text( dense_kernel, true );
			expect_contains( output, "#include <cstddef>" );
			expect_contains( output, "struct alignas(4) kd_b12_4" );
			expect_contains( output, "    std::uint32_t field_0;\n" );
			expect_contains( output, "    std::uint32_t field_4;\n" );
			expect_contains( output, "    std::uint32_t field_8;\n" );
			expect_contains( output, "static_assert(sizeof(kd_b12_4) == 12);" );
			expect_contains( output, "static_assert(alignof(kd_b12_4) == 4);" );
			expect_contains(
			    output, "static_assert(offsetof(kd_b12_4, field_4) == 4);" );
			expect_contains( output, "kd_p0.field_4" );
			EXPECT_FALSE( output.contains( "kd_param32" ) ) << output;
			EXPECT_FALSE( output.contains( "std::uint8_t b[12]" ) ) << output;
		}

		TEST( ParameterLayouts, EmitsFieldsForGVDBFloatReads )
		{
			const auto output = emit_text(
			    ".visible .entry gvdb(.param .align 4 .b8 pos[12], .param .u64 out)\n"
			    "{\n"
			    ".reg .f32 %f<4>;\n.reg .b64 %rd<2>;\n"
			    "ld.param.u64 %rd1, [out];\n"
			    "ld.param.f32 %f1, [pos];\n"
			    "ld.param.f32 %f2, [pos+4];\n"
			    "ld.param.f32 %f3, [pos+8];\n"
			    "add.f32 %f1, %f1, %f2;\n"
			    "add.f32 %f1, %f1, %f3;\n"
			    "st.global.f32 [%rd1], %f1;\n"
			    "ret;\n"
			    "}\n",
			    true );
			expect_contains( output, "struct alignas(4) kd_b12_4" );
			expect_contains( output, "std::uint32_t field_0;" );
			expect_contains( output, "std::uint32_t field_4;" );
			expect_contains( output, "std::uint32_t field_8;" );
			expect_contains( output, "kd_p0.field_4" );
			EXPECT_FALSE( output.contains( "kd_param32" ) ) << output;
		}

		TEST( ParameterLayouts, KeepsFlatOutputOnByteArrays )
		{
			const auto output = emit_text( dense_kernel, false );
			expect_contains( output, "struct alignas(4) kd_b12_4" );
			expect_contains( output, "std::uint8_t b[12];" );
			expect_contains( output, "kd_param32(&kd_p0, 4u)" );
			EXPECT_FALSE( output.contains( "field_4" ) ) << output;
		}

		TEST( ParameterLayouts, EmitsExplicitPaddingForGaps )
		{
			const auto output = emit_text(
			    ".visible .entry kernel(.param .align 8 .b8 in[16], .param .u64 out)\n"
			    "{\n"
			    ".reg .b32 %r<3>;\n.reg .b64 %rd<2>;\n"
			    "ld.param.u64 %rd1, [out];\n"
			    "ld.param.u32 %r1, [in];\n"
			    "ld.param.u32 %r2, [in+8];\n"
			    "add.u32 %r1, %r1, %r2;\n"
			    "st.global.u32 [%rd1], %r1;\n"
			    "ret;\n"
			    "}\n",
			    true );
			expect_contains( output, "struct alignas(8) kd_b16_8" );
			expect_contains( output, "    std::uint32_t field_0;\n" );
			expect_contains( output, "    std::uint8_t pad_4[4];\n" );
			expect_contains( output, "    std::uint32_t field_8;\n" );
			expect_contains( output, "    std::uint8_t pad_12[4];\n" );
			expect_contains( output, "static_assert(sizeof(kd_b16_8) == 16);" );
			expect_contains( output, "kd_p0.field_8" );
			EXPECT_FALSE( output.contains( "kd_param32" ) ) << output;
		}

		TEST( ParameterLayouts, RejectsOverlappingReadsKeepingByteArrays )
		{
			const auto output = emit_text(
			    ".visible .entry kernel(.param .align 4 .b8 in[12], .param .u64 out)\n"
			    "{\n"
			    ".reg .b16 %h1;\n.reg .b32 %r<3>;\n.reg .b64 %rd<2>;\n"
			    "ld.param.u64 %rd1, [out];\n"
			    "ld.param.u32 %r1, [in];\n"
			    "ld.param.u16 %h1, [in+2];\n"
			    "cvt.u32.u16 %r2, %h1;\n"
			    "add.u32 %r1, %r1, %r2;\n"
			    "st.global.u32 [%rd1], %r1;\n"
			    "ret;\n"
			    "}\n",
			    true );
			expect_contains( output, "std::uint8_t b[12];" );
			expect_contains( output, "kd_param32(&kd_p0, 0u)" );
			expect_contains( output, "kd_param16(&kd_p0, 2u)" );
			EXPECT_FALSE( output.contains( "field_0" ) ) << output;
		}

		TEST( ParameterLayouts, KeepsAddressTakenAggregatesAsBytes )
		{
			const auto output = emit_text(
			    ".visible .entry kernel(.param .align 4 .b8 in[12], .param .u64 out)\n"
			    "{\n"
			    ".reg .b32 %r<3>;\n.reg .b64 %rd<3>;\n"
			    "ld.param.u64 %rd1, [out];\n"
			    "mov.u64 %rd2, in;\n"
			    "ld.param.u32 %r1, [in];\n"
			    "ld.param.u32 %r2, [in+4];\n"
			    "add.u32 %r1, %r1, %r2;\n"
			    "st.global.u32 [%rd1], %r1;\n"
			    "st.global.u64 [%rd1+8], %rd2;\n"
			    "ret;\n"
			    "}\n",
			    true );
			expect_contains( output, "__grid_constant__" );
			expect_contains( output, "std::uint8_t b[12];" );
			expect_contains( output, "kd_param32(&kd_p0, 4u)" );
			EXPECT_FALSE( output.contains( "field_4" ) ) << output;
		}

		TEST( ParameterLayouts, KeepsFootprintsAnExternalArrayAbiReuses )
		{
			const auto output = emit_text(
			    ".extern .func (.param .align 4 .b8 r[12]) copy_bytes("
			    ".param .align 4 .b8 a[12]);\n"
			    ".visible .entry kernel(.param .align 4 .b8 in[12], .param .u64 out)\n"
			    "{\n"
			    ".reg .b32 %r<3>;\n.reg .b64 %rd<2>;\n"
			    "ld.param.u64 %rd1, [out];\n"
			    "ld.param.u32 %r1, [in];\n"
			    "ld.param.u32 %r2, [in+4];\n"
			    "add.u32 %r1, %r1, %r2;\n"
			    "st.global.u32 [%rd1], %r1;\n"
			    "ret;\n"
			    "}\n",
			    true );
			expect_contains( output, "std::uint8_t b[12];" );
			expect_contains( output, "kd_param32(&kd_p0, 4u)" );
			EXPECT_FALSE( output.contains( "field_4" ) ) << output;
		}

		TEST( ParameterLayouts, EmitsOneStructForRepeatedFootprints )
		{
			const auto output = emit_text(
			    ".visible .entry first(.param .align 4 .b8 in[12], .param .u64 out)\n"
			    "{\n"
			    ".reg .b32 %r<3>;\n.reg .b64 %rd<2>;\n"
			    "ld.param.u64 %rd1, [out];\n"
			    "ld.param.u32 %r1, [in];\n"
			    "ld.param.u32 %r2, [in+4];\n"
			    "add.u32 %r1, %r1, %r2;\n"
			    "st.global.u32 [%rd1], %r1;\n"
			    "ret;\n"
			    "}\n"
			    ".visible .entry second(.param .align 4 .b8 in[12], .param .u64 out)\n"
			    "{\n"
			    ".reg .b32 %r<4>;\n.reg .b64 %rd<2>;\n"
			    "ld.param.u64 %rd1, [out];\n"
			    "ld.param.u32 %r1, [in];\n"
			    "ld.param.u32 %r2, [in+4];\n"
			    "ld.param.u32 %r3, [in+8];\n"
			    "add.u32 %r1, %r1, %r2;\n"
			    "add.u32 %r1, %r1, %r3;\n"
			    "st.global.u32 [%rd1], %r1;\n"
			    "ret;\n"
			    "}\n",
			    true );
			EXPECT_EQ( occurrences( output, "struct alignas(4) kd_b12_4" ), 1u )
			    << output;
			EXPECT_EQ( occurrences( output, "kd_p0.field_4" ), 2u ) << output;
		}
	}
}
