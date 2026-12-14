#include <kerneldec/cuda/emit.hh>
#include <kerneldec/ptx/lift.hh>
#include <kerneldec/ptx/module.hh>

#include <gtest/gtest.h>

#include <string>
#include <string_view>
#include <utility>
#include <variant>

namespace kerneldec
{
	namespace
	{
		constexpr std::string_view registers
		    = ".reg .b32 %r<12>; .reg .f32 %f<4>; .reg "
		      ".u16 %h; .reg .b64 %t; .reg .pred %p; .reg .b16 %g<4>;\n";

		std::string module_text( std::string_view body, std::string_view version = "9.5",
		    std::string_view target = "sm_80" )
		{
			return ".version " + std::string( version ) + "\n.target "
			    + std::string( target )
			    + "\n.address_size 64\n.visible .entry kernel()\n{\n"
			    + std::string( registers ) + std::string( body ) + "\n}\n";
		}

		void expect_span( const diagnostic& error, const std::string& text,
		    std::string_view offending, std::string_view message )
		{
			EXPECT_EQ( error.message, message );
			const auto offset
			    = text.find( offending, text.find( "{\n" ) + registers.size() );
			ASSERT_NE( offset, std::string::npos );
			EXPECT_EQ( error.span.offset, offset );
			EXPECT_EQ( error.span.length, offending.size() );
		}

		void expect_parse_error(
		    std::string_view body, std::string_view offending, std::string_view message )
		{
			const auto text = module_text( body );
			const auto parsed = ptx::parse_module( text );
			ASSERT_FALSE( parsed ) << text;
			expect_span( parsed.error(), text, offending, message );
		}

		void expect_lift_error( std::string_view body, std::string_view offending,
		    std::string_view message, std::string_view version = "9.5",
		    std::string_view target = "sm_80" )
		{
			const auto text = module_text( body, version, target );
			const auto parsed = ptx::parse_module( text );
			ASSERT_TRUE( parsed ) << parsed.error().message << "\n" << text;
			const auto lifted = ptx::lift( *parsed );
			ASSERT_FALSE( lifted ) << text;
			expect_span( lifted.error(), text, offending, message );
		}

		ir::kernel lift_kernel( std::string_view body )
		{
			const auto parsed = ptx::parse_module( module_text( body ) );
			EXPECT_TRUE( parsed ) << parsed.error().message;
			auto lifted = ptx::lift( *parsed );
			EXPECT_TRUE( lifted ) << lifted.error().message;
			return std::move( lifted->kernels.front() );
		}

		std::string emit( std::string_view body, bool readable = false )
		{
			const auto parsed = ptx::parse_module( module_text( body ) );
			EXPECT_TRUE( parsed ) << parsed.error().message;
			const auto lifted = ptx::lift( *parsed );
			EXPECT_TRUE( lifted ) << lifted.error().message;
			const auto emitted = cuda::emit_cuda( *lifted, { .readable = readable } );
			EXPECT_TRUE( emitted ) << emitted.error().message;
			return *emitted;
		}

		void expect_contains( std::string_view output, std::string_view expected )
		{
			EXPECT_NE( output.find( expected ), std::string_view::npos )
			    << "missing: " << expected << "\n"
			    << output;
		}
	}

	TEST( TextureFamily, LiftsFetchWithoutPaddingElements )
	{
		const auto kernel = lift_kernel(
		    "tex.grad.3d.v4.s32.f32 {%r0, %r1, %r2, %r3}, [%t, {%f0, %f1, %f2, %r9}], "
		    "{%f3, %f0, %f1, %r10}, {%f1, %f2, %f3, %r11};" );
		ASSERT_EQ( kernel.statements.size(), 1u );
		const auto& fetch = std::get<ir::texture_fetch>( kernel.statements[ 0 ].operation );
		EXPECT_EQ( fetch.geometry, ir::texture_geometry::d3 );
		EXPECT_EQ( fetch.lod, ir::texture_lod::gradient );
		EXPECT_EQ( fetch.element, ir::texture_element::s32 );
		EXPECT_EQ( fetch.coordinate_count, 3u );
		EXPECT_EQ( fetch.gradient_count, 3u );
		EXPECT_FALSE( fetch.resident );
		ASSERT_TRUE( fetch.destinations[ 3 ] );
		EXPECT_EQ( fetch.destinations[ 3 ]->index, 3u );
	}

	TEST( TextureFamily, LiftsBaseAsImplicitLevelZero )
	{
		const auto base = lift_kernel(
		    "tex.base.2d.v4.f32.f32 {%r0, %r1, %r2, %r3}, [%t, {%f0, %f1}];" );
		const auto& fetch = std::get<ir::texture_fetch>( base.statements[ 0 ].operation );
		EXPECT_EQ( fetch.lod, ir::texture_lod::base );
	}

	TEST( TextureFamily, LiftsOffsetsDepthAndHalfResults )
	{
		const auto kernel = lift_kernel(
		    "tex.level.3d.v4.f16.f32 {%g0, %g1, %g2, %g3}, [%t, {%f0, %f1, %f2, %r9}], "
		    "%f3, "
		    "{%r4, %r5, %r6, %r10};\n"
		    "tld4.a.a2d.v4.u32.f32 {%r0, %r1, %r2, %r3}, [%t, {%r4, %f0, %f1, %r9}], {%r5, "
		    "%r6}, %f2;\n"
		    "tex.2d.v2.f16x2.f32 {%r0, %r1}, [%t, {%f0, %f1}];" );
		ASSERT_EQ( kernel.statements.size(), 3u );
		const auto& half = std::get<ir::texture_fetch>( kernel.statements[ 0 ].operation );
		EXPECT_EQ( half.element, ir::texture_element::f16 );
		EXPECT_TRUE( half.offsets );
		EXPECT_FALSE( half.depth );
		const auto& gather
		    = std::get<ir::texture_fetch>( kernel.statements[ 1 ].operation );
		EXPECT_EQ( gather.geometry, ir::texture_geometry::array2d );
		EXPECT_EQ( gather.gather, 3u );
		EXPECT_TRUE( gather.offsets );
		EXPECT_TRUE( gather.depth );
		const auto& pair = std::get<ir::texture_fetch>( kernel.statements[ 2 ].operation );
		EXPECT_EQ( pair.element, ir::texture_element::f16x2 );
	}

	TEST( TextureFamily, RendersCudaTextureObjectFunctions )
	{
		expect_contains( emit( "tex.1d.v4.u32.s32 {%r0, %r1, %r2, %r3}, [%t, {%r4}];" ),
		    "const uint4 kd_texel = tex1Dfetch<uint4>(kd_r17, kd_s32(kd_r4));" );
		expect_contains( emit( "tex.level.acube.v4.f32.f32 {%r0, %r1, %r2, %r3}, [%t, "
		                       "{%r4, %f0, %f1, %f2}], %f3;" ),
		    "texCubemapLayeredLod<float4>(kd_r17, __uint_as_float(kd_r12), "
		    "__uint_as_float(kd_r13), __uint_as_float(kd_r14), kd_s32(kd_r4), "
		    "__uint_as_float(kd_r15));" );
		expect_contains( emit( "tex.grad.a2d.v4.s32.f32 {%r0, %r1, %r2, %r3}|%p, [%t, "
		                       "{%r4, %f0, %f1, %r5}], "
		                       "{%f2, %f3}, {%f3, %f2};" ),
		    "tex2DLayeredGrad<int4>(kd_r17, __uint_as_float(kd_r12), "
		    "__uint_as_float(kd_r13), "
		    "kd_s32(kd_r4), make_float2(__uint_as_float(kd_r14), __uint_as_float(kd_r15)), "
		    "make_float2(__uint_as_float(kd_r15), __uint_as_float(kd_r14)), "
		    "&kd_resident);" );
		expect_contains(
		    emit( "tld4.b.2d.v4.f32.f32 {%r0, %r1, %r2, %r3}|%p, [%t, {%f0, %f1}];" ),
		    "tex2Dgather<float4>(kd_r17, __uint_as_float(kd_r12), __uint_as_float(kd_r13), "
		    "&kd_resident, 2);" );
	}

	TEST( TextureFamily, ReadsNativeCoordinatesGradientsAndLevelsButNotLayers )
	{
		const auto output = emit( "add.rn.f32 %f0, %f1, 0.5;\n"
		                          "tex.grad.a1d.v4.u32.f32 {%r0, %r1, %r2, %r3}, "
		                          "[%t, {%r4, %f0}], {0.5}, {1.0};\n"
		                          "tex.level.1d.v4.u32.f32 {%r5, %r6, %r7, %r8}, "
		                          "[%t, {0.5}], 1.0;",
		    true );
		constexpr std::string_view addition = "__fadd_rn(kd_fp_f32(f1), 0.5f)";
		constexpr std::string_view call = "tex1DLayeredGrad<uint4>(t, ";
		const auto start = output.find( call );
		ASSERT_NE( start, std::string::npos ) << output;
		const auto begin = start + call.size();
		const auto end = output.find( ", kd_s32(r4)", begin );
		ASSERT_NE( end, std::string::npos ) << output;
		const std::string coordinate = output.substr( begin, end - begin );
		const bool inlined = coordinate == std::string( addition )
		    || coordinate == "(" + std::string( addition ) + ")";
		const bool named
		    = output.find( "float " + coordinate + " = " + std::string( addition ) + ";" )
		    != std::string::npos;
		EXPECT_TRUE( inlined || named ) << output;
		expect_contains( output, ", kd_s32(r4), 0.5f, 1.0f);" );
		expect_contains( output, "tex1DLod<uint4>(t, 0.5f, 1.0f);" );
	}

	TEST( TextureFamily, CopiesOnlyReadChannelsOfReadableFetch )
	{
		const auto output = emit( "tex.1d.v4.f32.f32 {%r0, %r1, %r2, %r3}, [%t, {%f0}];\n"
		                          "st.global.u32 [%t], %r0;",
		    true );
		expect_contains( output, "r0 = __float_as_uint(kd_texel.x);" );
		EXPECT_EQ( output.find( "kd_texel.y" ), std::string::npos ) << output;
		EXPECT_EQ( output.find( "kd_texel.z" ), std::string::npos ) << output;
		EXPECT_EQ( output.find( "kd_texel.w" ), std::string::npos ) << output;
		EXPECT_EQ( output.find( "r1" ), std::string::npos ) << output;
		EXPECT_EQ( output.find( "r2" ), std::string::npos ) << output;
		EXPECT_EQ( output.find( "r3" ), std::string::npos ) << output;
	}

	TEST( TextureFamily, CopiesMixedReadChannelsInChannelOrder )
	{
		const auto output
		    = emit( "tex.2d.v4.u32.f32 {%r0, %r1, %r2, %r3}, [%t, {%f0, %f1}];\n"
		            "add.u32 %r4, %r0, %r2;\n"
		            "st.global.u32 [%t], %r4;",
		        true );
		expect_contains( output, "r0 = kd_texel.x;" );
		expect_contains( output, "r2 = kd_texel.z;" );
		EXPECT_EQ( output.find( "kd_texel.y" ), std::string::npos ) << output;
		EXPECT_EQ( output.find( "kd_texel.w" ), std::string::npos ) << output;
		EXPECT_EQ( output.find( "std::uint32_t r1" ), std::string::npos ) << output;
		EXPECT_EQ( output.find( "std::uint32_t r3" ), std::string::npos ) << output;
	}

	TEST( TextureFamily, KeepsFetchWithoutBindingUnreadChannels )
	{
		const auto output
		    = emit( "tex.1d.v4.f32.f32 {%r0, %r1, %r2, %r3}, [%t, {%f0}];", true );
		expect_contains( output, "{ tex1D<float4>(" );
		EXPECT_EQ( output.find( "kd_texel" ), std::string::npos ) << output;
		EXPECT_EQ( output.find( "r0" ), std::string::npos ) << output;
	}

	TEST( TextureFamily, KeepsResidencyFlagOfReadableFetch )
	{
		const auto output
		    = emit( "tex.2d.v4.u32.f32 {%r0, %r1, %r2, %r3}|%p, [%t, {%f0, %f1}];\n"
		            "@%p bra DONE;\n"
		            "st.global.u32 [%t], %r0;\n"
		            "DONE:\n"
		            "ret;",
		        true );
		expect_contains( output, "&kd_resident" );
		expect_contains( output, "p = kd_resident;" );
		expect_contains( output, "r0 = kd_texel.x;" );
		EXPECT_EQ( output.find( "kd_texel.y" ), std::string::npos ) << output;
	}

	TEST( TextureFamily, KeepsSinkAndInstructionSpellingOfReadableFetch )
	{
		// Discarded channels still occupy output slots in the asm.
		const auto output
		    = emit( "tex.2d.v4.f32.f32 {%r0, _, %r2, %r3}, [%t, {%f0, %f1}];\n"
		            "st.global.u32 [%t], %r0;",
		        true );
		expect_contains( output, "tex.2d.v4.f32.f32 {%0, _, %1, %2}, [%3, {%4, %5}];" );
		expect_contains( output, "\"=r\"(r2), \"=r\"(r3)" );
		EXPECT_EQ( output.find( "texel." ), std::string::npos ) << output;
		EXPECT_EQ( output.find( "kd_texel" ), std::string::npos ) << output;
	}

	TEST( TextureFamily, KeepsInstructionSpellingWithUnreadChannels )
	{
		// CUDA has no intrinsic for `.base`.
		const auto output
		    = emit( "tex.base.2d.v4.u32.f32 {%r0, %r1, %r2, %r3}, [%t, {%f0, %f1}];\n"
		            "st.global.u32 [%t], %r0;",
		        true );
		expect_contains(
		    output, "tex.base.2d.v4.u32.f32 {%0, %1, %2, %3}, [%4, {%5, %6}];" );
		expect_contains( output, "\"=r\"(r1), \"=r\"(r2), \"=r\"(r3)" );
		EXPECT_EQ( output.find( "texel." ), std::string::npos ) << output;
	}

	TEST( TextureFamily, CopiesEveryChannelWithoutReadableStorage )
	{
		const auto output = emit( "tex.1d.v4.f32.f32 {%r0, %r1, %r2, %r3}, [%t, {%f0}];\n"
		                          "st.global.u32 [%t], %r0;" );
		expect_contains( output, "kd_texel.y" );
		expect_contains( output, "kd_texel.z" );
		expect_contains( output, "kd_texel.w" );
		expect_contains( output, "std::uint32_t kd_r1{};" );
	}

	TEST( TextureFamily, RendersSpellingsWithoutCudaFunctionAsIdenticalInstruction )
	{
		expect_contains( emit( "tex.2d.v4.f32.f32 {%r0, %r1, %r2, %r3}, [%t, {%f0, %f1}], "
		                       "{%r4, %r5}, %f2;" ),
		    "asm volatile(\"tex.2d.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5, %6}], {%7, %8}, "
		    "%9;\" : \"=r\"(kd_r0), \"=r\"(kd_r1), \"=r\"(kd_r2), \"=r\"(kd_r3) : "
		    "\"l\"(kd_r17), \"r\"(kd_r12), \"r\"(kd_r13), \"r\"(kd_r4), \"r\"(kd_r5), "
		    "\"r\"(kd_r14))" );
		expect_contains( emit( "tex.grad.3d.v4.f16.f32 {%g0, %g1, %g2, %g3}, [%t, {%f0, "
		                       "%f1, %f2, %r9}], {%f3, %f0, %f1, %r10}, {%f1, %f2, %f3, "
		                       "%r11};" ),
		    "asm volatile(\"tex.grad.3d.v4.f16.f32 {%0, %1, %2, %3}, [%4, {%5, %6, %7, "
		    "%7}], {%8, %9, %10, %10}, {%11, %12, %13, %13};\" : \"=h\"(kd_r19)" );
		expect_contains(
		    emit( "tld4.r.cube.v4.f32.f32 {%r0, %r1, %r2, %r3}|%p, [%t, {%f0, %f1, %f2, "
		          "%f3}];" ),
		    "{ std::uint32_t kd_resident; asm volatile(\"{\\n\\t.reg .pred p;\\n\\ttld4.r."
		    "cube.v4.f32.f32 {%0, %1, %2, %3}|p, [%5, {%6, %7, %8, %8}];\\n\\tselp.u32 %4, "
		    "1, 0, p;\\n\\t}\" : \"=r\"(kd_r0), \"=r\"(kd_r1), \"=r\"(kd_r2), "
		    "\"=r\"(kd_r3), "
		    "\"=r\"(kd_resident) : \"l\"(kd_r17), \"r\"(kd_r12), \"r\"(kd_r13), "
		    "\"r\"(kd_r14)); kd_r18 = kd_resident != 0u; }" );
		expect_contains(
		    emit( "tex.base.a2dms.v2.f16x2.s32 {%r0, %r1}, [%t, {%r4, %r5, %r6, %r7}];" ),
		    "asm volatile(\"tex.base.a2dms.v2.f16x2.s32 {%0, %1}, [%2, {%3, %4, %5, "
		    "%6}];\"" );
	}

	TEST( TextureFamily, RendersQueriesWithIdenticalInstructions )
	{
		const auto query = emit( "txq.level.height.b32 %r0, [%t], %r1;" );
		expect_contains( query, "asm volatile(\"txq.level.height.b32 %0, [%1], %2;\"" );
		expect_contains( query, "kd_r0 = kd_txq_level_height(kd_r17, kd_r1);" );
		const auto attributes = emit( "txq.filter_mode.b32 %r0, [%t];\n"
		                              "txq.addr_mode_2.b32 %r1, [%t];\n"
		                              "txq.channel_data_type.b32 %r2, [%t];\n"
		                              "txq.num_samples.b32 %r3, [%t];" );
		expect_contains( attributes, "asm volatile(\"txq.filter_mode.b32 %0, [%1];\"" );
		expect_contains( attributes, "kd_r1 = kd_txq_addr_mode_2(kd_r17);" );
		expect_contains( attributes, "txq.channel_data_type.b32 %0, [%1];" );
		expect_contains( attributes, "txq.num_samples.b32 %0, [%1];" );
		const auto test = emit( "istypep.samplerref %p, %t;" );
		expect_contains( test, "istypep.samplerref p, %1;" );
		expect_contains( test, "kd_istypep_samplerref(kd_r17)" );
	}

	TEST( TextureFamily, KeepsImmediateQueryLevelAndChecksRegisterWidth )
	{
		const auto kernel = lift_kernel( "txq.level.width.b32 %r0, [%t], 1;" );
		const auto& query
		    = std::get<ir::resource_query>( kernel.expressions.back().operation );
		ASSERT_TRUE( query.level );
		EXPECT_EQ(
		    std::get<ir::constant>( kernel.expressions[ query.level->index ].operation )
		        .value,
		    1u );
		expect_lift_error( "txq.level.depth.b32 %r0, [%t], %f1;", "%f1",
		    "expected a 32-bit integer or bit-size register" );
		expect_lift_error( "txq.level.height.b32 %r0, [%t], %h;", "%h",
		    "expected a 32-bit integer or bit-size register" );
		expect_lift_error( "txq.level.width.b32 %r0, [%t], 1.0;", "1.0",
		    "floating-point literals require a floating-point or bit-size instruction "
		    "type" );
	}

	TEST( TextureFamily, UsesIntegerStorageForFloatingVectorsWithoutConversion )
	{
		const auto output
		    = emit( ".reg .u32 %u<6>; .reg .s32 %s<4>; .reg .v2 .u32 coords;\n"
		            "tex.1d.v4.f32.f32 {%u0, _, %u2, _}, [%t, {%u0}];\n"
		            "tex.a2d.v4.f16.f32 {_, %h, _, _}|%p, [%t, {%u0, %f0, %f1, %r0}], "
		            "{-8, 7}, %r3;\n"
		            "tld4.r.2d.v4.f32.f32 {_, %s0, _, %s1}, [%t, coords];\n"
		            "tex.2d.v4.f32.f32 {%u0, %u1, %u2, %u3}, [%t, {%s2, %s3}];" );
		expect_contains( output, "tex.1d.v4.f32.f32 {%0, _, %1, _}, [%2, {%3}];" );
		expect_contains( output,
		    "tex.a2d.v4.f16.f32 {_, %0, _, _}|p, [%2, {%3, %4, %5, %5}], {-8, 7}, %6;" );
		expect_contains( output, "tld4.r.2d.v4.f32.f32 {_, %0, _, %1}, [%2, {%3, %4}];" );
		expect_contains( output, "tex2D<float4>(" );
	}

	TEST( TextureFamily, RejectsTrailingIntegersThatDoNotEncodeDepthCompare )
	{
		expect_lift_error( ".reg .u32 %u<2>; tex.2d.v4.f32.f32 {%r1, _, _, _}, "
		                   "[%t, {%f0, %f1}], %u1;",
		    "%u1", "expected a 32-bit floating-point or bit-size register" );
		expect_lift_error( ".reg .s32 %s<2>; tld4.g.2d.v4.f32.f32 {%r1, _, _, _}, "
		                   "[%t, {%f0, %f1}], {0, 1}, %s1;",
		    "%s1", "expected a 32-bit floating-point or bit-size register" );
		expect_lift_error( "tex.2d.v4.f32.f32 {%r1, _, _, _}, [%t, {%f0, %f1}], 17;", "17",
		    "integer literals cannot be used as floating-point operands" );
	}

	TEST( TextureFamily, KeepsScalarAndPackedOperandsStrict )
	{
		expect_lift_error( ".reg .u32 %u<2>; tex.1d.v4.f32.f32 {%r0, _, _, _}, [%t, %u0];",
		    "%u0", "expected a 32-bit floating-point or bit-size register" );
		expect_lift_error( "tex.2d.v4.f32.f32 {%r0, _, _, _}, [%t, {%f0, %h}];", "%h",
		    "expected a 32-bit floating-point or bit-size register" );
		expect_lift_error( ".reg .u32 x; tex.2d.v4.f32.f32 {%r0, _, _, _}, [%t, {x, %f1}];",
		    "%f1", "expected a 32-bit integer or bit-size register" );
		expect_lift_error( ".reg .u32 x; tex.1d.v4.f32.f32 {x, _, %f0, _}, [%t, %f1];",
		    "%f0", "expected a 32-bit integer or bit-size register" );
		expect_lift_error( ".reg .u32 %u<2>; tex.1d.v2.f16x2.f32 {%r0, %u1}, [%t, %f1];",
		    "%u1", "expected a .f16x2 or 32-bit bit-size register" );
		expect_parse_error( "tex.1d.v2.f16x2.f32 {%r0, _}, [%t, %f1];", "_",
		    "sink symbol '_' is not allowed here" );
		expect_parse_error( "tex.1d.v4.f32.f32 {%r0, %r1, %r2, %r3}|_, [%t, %f1];", "_",
		    "sink symbol '_' is not allowed here" );
		expect_parse_error( "tex.grad.1d.v4.f32.f32 {%r0, _, _, _}, [%t, %f0], %f1, %f2;",
		    "%f1", "expected '{'" );
	}

	TEST( TextureFamily, RejectsRepeatedLiveDestinationsAtTheSecondUse )
	{
		const auto text = module_text( "tex.1d.v4.f32.f32 {%r0, _, _, %r0}, [%t, %f0];" );
		const auto parsed = ptx::parse_module( text );
		ASSERT_TRUE( parsed ) << parsed.error().message;
		const auto lifted = ptx::lift( *parsed );
		ASSERT_FALSE( lifted );
		EXPECT_EQ( lifted.error().message, "texture destinations must be distinct" );
		EXPECT_EQ( lifted.error().span.offset, text.rfind( "%r0" ) );
	}

	TEST( TextureFamily, RejectsUnsupportedSpellings )
	{
		expect_parse_error(
		    "tex.2d.v4.f32.f32 {%r0, %r1, %r2, %r3}, [%t, %r9, {%f0, %f1}];", "%r9",
		    "explicit sampler operands are unsupported" );
		const auto cube = ptx::parse_module( module_text(
		    "tex.cube.v4.f32.f32 {%r0, %r1, %r2, %r3}, [%t, {%f0, %f1, %f2, %f3}], {%r4, "
		    "%r5};" ) );
		ASSERT_FALSE( cube );
		EXPECT_EQ( cube.error().message, "cubemap textures take no offset vector" );
		expect_parse_error( ".global .samplerref smp;", ".samplerref",
		    "'.samplerref' variables are unsupported: CUDA has no texture, sampler or "
		    "surface references" );
		expect_parse_error( "txq.level.filter_mode.b32 %r0, [%t], %r1;", ".filter_mode",
		    "unsupported modifier '.filter_mode'" );
		expect_parse_error( "txq.force_unnormalized_coords.b32 %r0, [%t];",
		    ".force_unnormalized_coords",
		    "'.force_unnormalized_coords' requires a .samplerref in independent texture "
		    "mode" );
		expect_lift_error( "tex.1d.v4.u32.s32 {_, _, _, _}, [%t, %r4];", "{_, _, _, _}",
		    "texture fetch must retain at least one result" );
		expect_lift_error( "tex.grad.1d.v4.u32.s32 {%r0, _, _, _}, [%t, {3}], "
		                   "{0.25}, {17};",
		    "17", "integer literals cannot be used as floating-point operands" );
		expect_lift_error( "tex.cube.v4.f32.s32 {%r0, %r1, %r2, %r3}, "
		                   "[%t, {%r4, %r5, %r6, %r7}];",
		    "{%r4, %r5, %r6, %r7}", "tld4 and cubemaps require .f32 coordinates" );
		expect_lift_error( "tex.2d.v4.f32.s32 {%r0, %r1, %r2, %r3}, [%t, {%r4, %r5}], %f0;",
		    "%f0", "depth compare requires .f32 coordinates" );
		expect_lift_error( "tex.2d.v4.f32.f32 {%r0, %r1, %r2, %r3}, [%t, {%f0, %f1}], "
		                   "{1, 0f3F800000};",
		    "0f3F800000", "texture offsets must be registers or 32-bit integers" );
		expect_lift_error(
		    "tex.2dms.v4.f32.f32 {%r0, %r1, %r2, %r3}, [%t, {%r4, %r5, %r6, %r7}];",
		    "{%r4, %r5, %r6, %r7}", "multisample textures require .s32 coordinates" );
		expect_lift_error(
		    "tex.level.2dms.v4.f32.s32 {%r0, %r1, %r2, %r3}, [%t, {%r4, %r5, "
		    "%r6, %r7}], %r8;",
		    "{%r4, %r5, %r6, %r7}", "multisample textures take no .level or .grad" );
		expect_lift_error( "tex.3d.v4.f32.f32 {%r0, %r1, %r2, %r3}, [%t, {%f0, %f1, %f2, "
		                   "%f3}], %r4;",
		    "%r4", "3d and multisample textures take no depth-compare operand" );
		expect_lift_error( "tex.2d.v2.f32.f32 {%r0, %r1}, [%t, {%f0, %f1}];",
		    "tex.2d.v2.f32.f32", "'tex.2d.v2.f32' does not support type .f32" );
	}

	TEST( TextureFamily, RendersIntegerCoordinatesAndImmediateOffsetsIdentically )
	{
		const auto output = emit(
		    "tex.level.a2d.v4.u32.s32 {%r0, %r1, %r2, %r3}, [%t, {%r4, %r5, %r6, %r7}], "
		    "%r8, {-3, %r9};\ntld4.g.2d.v4.f32.f32 {%r0, %r1, %r2, %r3}, [%t, {%f0, %f1}], "
		    "{31, 0x7};" );
		expect_contains( output,
		    "tex.level.a2d.v4.u32.s32 {%0, %1, %2, %3}, [%4, {%5, %6, "
		    "%7, %7}], %8, {-3, %9};" );
		expect_contains( output,
		    "tld4.g.2d.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5, %6}], "
		    "{31, 7};" );
		const auto kernel
		    = lift_kernel( "tex.3d.v4.f32.s32 {%r0, %r1, %r2, %r3}, [%t, {%r4, %r5, %r6, "
		                   "%r7}], {1, %r8, -2, 5};" );
		const auto& fetch = std::get<ir::texture_fetch>( kernel.statements[ 0 ].operation );
		EXPECT_TRUE( fetch.integer_coordinates );
		ASSERT_TRUE( fetch.offsets );
		EXPECT_EQ( fetch.offsets->immediate_mask, 0b101u );
	}

	TEST( TextureFamily, RetainsIntegerGradientAndCountsOnlyLiveOutputs )
	{
		const auto output
		    = emit( "tex.grad.1d.v4.f32.s32 {%r0, _, %r2, _}|%p, [%t, {%r4}], "
		            "{%f0}, {%f1}, {-3};" );
		expect_contains( output,
		    "tex.grad.1d.v4.f32.s32 {%0, _, %1, _}|p, [%3, {%4}], {%5}, {%6}, {-3};" );
		expect_contains( output, "selp.u32 %2, 1, 0, p;" );
		expect_contains( output, "\"=r\"(kd_r0), \"=r\"(kd_r2), \"=r\"(kd_resident)" );
	}

	TEST( TextureFamily, ReadsTypedLiteralsAndDropsLegacyPadding )
	{
		const auto kernel = lift_kernel(
		    "tex.level.2d.v4.f32.f32 {_, %r1, _, %r3}, [%t, {0.5, %f1, %r6, %r7}], "
		    "1.5, {-2, 1, %r8, %r9}, 0.25;" );
		const auto& fetch = std::get<ir::texture_fetch>( kernel.statements[ 0 ].operation );
		EXPECT_EQ( fetch.coordinate_count, 2u );
		EXPECT_FALSE( fetch.destinations[ 0 ] );
		EXPECT_TRUE( fetch.destinations[ 1 ] );
		const auto bits = [ & ]( ir::expression_id id )
		{
			return std::get<ir::constant>( kernel.expressions[ id.index ].operation )
			    .value;
		};
		EXPECT_EQ( bits( fetch.coordinates[ 0 ] ), 0x3f000000u );
		EXPECT_EQ( bits( fetch.level ), 0x3fc00000u );
		ASSERT_TRUE( fetch.depth );
		EXPECT_EQ( bits( *fetch.depth ), 0x3e800000u );
		const auto output
		    = emit( ".reg .v4 .b32 coords; .reg .v2 .s32 delta;\n"
		            "tld4.g.2d.v4.u32.f32 {_, %r1, _, %r3}, [%t, coords], delta;" );
		expect_contains(
		    output, "tld4.g.2d.v4.u32.f32 {_, %0, _, %1}, [%2, {%3, %4}], {%5, %6};" );
	}

	TEST( TextureFamily, KeepsIntegerLodAndGradientInstructions )
	{
		const auto output
		    = emit( "tex.base.1d.v4.u32.s32 {%r0, %r1, %r2, %r3}, [%t, {%r4}];\n"
		            "tex.level.1d.v4.s32.s32 {%r0, %r1, %r2, %r3}, [%t, {%r4}], %r5;\n"
		            "tex.grad.2d.v4.f32.s32 {%r0, %r1, %r2, %r3}, [%t, {%r4, %r5}], "
		            "{%f0, %f1}, {%f2, %f3};" );
		expect_contains( output, "tex.base.1d.v4.u32.s32 {" );
		expect_contains(
		    output, "tex.level.1d.v4.s32.s32 {%0, %1, %2, %3}, [%4, {%5}], %6;" );
		expect_contains( output,
		    "tex.grad.2d.v4.f32.s32 {%0, %1, %2, %3}, "
		    "[%4, {%5, %6}], {%7, %8}, {%9, %10};" );
		expect_lift_error(
		    "tex.level.1d.v4.f32.s32 {%r0, %r1, %r2, %r3}, [%t, {%r4}], %f0;", "%f0",
		    "expected a 32-bit integer or bit-size register" );
	}

	TEST( TextureFamily, ChecksIndirectQueryRequirements )
	{
		const auto accepts
		    = []( std::string_view body, std::string_view version, std::string_view target )
		{
			const auto parsed
			    = ptx::parse_module( module_text( body, version, target ) );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			const auto lifted = ptx::lift( *parsed );
			EXPECT_TRUE( lifted ) << lifted.error().message;
		};
		accepts( "txq.channel_order.b32 %r0, [%t]; txq.filter_mode.b32 %r1, [%t];", "3.1",
		    "sm_20" );
		accepts( "txq.array_size.b32 %r0, [%t]; txq.num_mipmap_levels.b32 %r1, [%t];",
		    "4.1", "sm_20" );
		accepts( "txq.num_samples.b32 %r0, [%t];", "4.1", "sm_30" );
		expect_lift_error( "txq.channel_order.b32 %r0, [%t];", "txq.channel_order.b32",
		    "'txq.channel_order.b32' requires PTX 3.1 or newer", "3.0", "sm_20" );
		expect_lift_error( "txq.array_size.b32 %r0, [%t];", "txq.array_size.b32",
		    "'txq.array_size.b32' requires PTX 4.1 or newer", "4.0", "sm_20" );
		expect_lift_error( "txq.num_mipmap_levels.b32 %r0, [%t];",
		    "txq.num_mipmap_levels.b32",
		    "'txq.num_mipmap_levels.b32' requires PTX 4.1 or newer", "4.0", "sm_20" );
		expect_lift_error( "txq.num_samples.b32 %r0, [%t];", "txq.num_samples.b32",
		    "'txq.num_samples.b32' requires sm_30 or newer", "4.1", "sm_20" );
		expect_lift_error( "txq.addr_mode_1.b32 %r0, [%r1];", "%r1",
		    "expected a 64-bit address register" );
		expect_lift_error( "txq.filter_mode.b32 %r0, [%t];", "txq.filter_mode.b32",
		    "texture instructions in 'texmode_independent' modules are unsupported", "9.5",
		    "sm_80,texmode_independent" );
	}

	TEST( TextureFamily, ChecksOperandsAndRequirements )
	{
		expect_lift_error( "tex.2d.v4.f32.f32 {%r0, %r1, %r2, %h}, [%t, {%f0, %f1}];", "%h",
		    "expected a 32-bit floating-point or bit-size register" );
		expect_lift_error( "tex.2d.v4.f32.f32 {%r0, %r1, %r2, %r3}|%p, [%t, {%f0, %f1}];",
		    "tex.2d.v4.f32.f32", "'tex.2d.v4.f32' requires PTX 7.1 or newer", "7.0" );
		expect_lift_error( "tex.2d.v4.f32.f32 {%r0, %r1, %r2, %r3}, [%t, {%f0, %f1}], "
		                   "{%r4, %r5};",
		    "tex.2d.v4.f32.f32", "'tex.2d.v4.f32' requires PTX 4.3 or newer", "4.2",
		    "sm_30" );
		expect_lift_error(
		    "tld4.r.acube.v4.f32.f32 {%r0, %r1, %r2, %r3}, [%t, {%r4, %f0, %f1, %f2}];",
		    "tld4.r.acube.v4.f32.f32", "'tld4.r.acube.v4.f32' requires sm_30 or newer",
		    "4.3", "sm_20" );
		expect_lift_error( "tex.2d.v4.f16.f32 {%g0, %g1, %g2, %g3}, [%t, {%f0, %f1}];",
		    "tex.2d.v4.f16.f32", "'tex.2d.v4.f16' requires sm_53 or newer", "9.5",
		    "sm_52" );
		expect_lift_error( "tex.2d.v4.f16.f32 {%r0, %r1, %r2, %r3}, [%t, {%f0, %f1}];",
		    "%r0", "expected a 16-bit floating-point or bit-size register" );
		expect_lift_error( "tex.2d.v4.f32.f32 {%r0, %r1, %r2, %r3}, [%t, {%f0, %f1}], "
		                   "{%r4, %f3};",
		    "%f3", "expected a 32-bit integer or bit-size register" );
		expect_lift_error( "txq.level.width.b32 %r0, [%t], %r1;", "txq.level.width.b32",
		    "'txq.level.width.b32' requires sm_30 or newer", "4.3", "sm_20" );
		expect_lift_error(
		    "istypep.texref %p, %r0;", "%r0", "expected a 64-bit address register" );
	}
}
