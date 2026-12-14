#include <kerneldec/cuda/emit.hh>
#include <kerneldec/ptx/lift.hh>
#include <kerneldec/ptx/module.hh>

#include <gtest/gtest.h>

#include <array>
#include <string>
#include <string_view>
#include <utility>
#include <variant>

namespace kerneldec
{
	namespace
	{
		constexpr std::string_view registers
		    = ".reg .b32 %a, %b, %c, %d; .reg .b64 %x, %y; .reg .b16 %h, %g; "
		      ".reg .b8 %byte; .reg .f32 %f, %e; .reg .f64 %w; .reg .pred %p;\n";

		std::string module_text( std::string_view body, std::string_view version = "9.5",
		    std::string_view target = "sm_80" )
		{
			return ".version " + std::string( version ) + "\n.target "
			    + std::string( target )
			    + "\n.address_size 64\n.visible .entry kernel(.param .u64 n)\n{\n"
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

		ir::kernel lift_kernel( std::string_view body, std::string_view target = "sm_80" )
		{
			const auto parsed = ptx::parse_module( module_text( body, "9.5", target ) );
			EXPECT_TRUE( parsed ) << parsed.error().message;
			auto lifted = ptx::lift( *parsed );
			EXPECT_TRUE( lifted ) << lifted.error().message;
			return std::move( lifted->kernels.front() );
		}

		std::string emit( std::string_view body, std::string_view target = "sm_80",
		    cuda::emit_options options = {} )
		{
			const auto parsed = ptx::parse_module( module_text( body, "9.5", target ) );
			EXPECT_TRUE( parsed ) << parsed.error().message;
			const auto lifted = ptx::lift( *parsed );
			EXPECT_TRUE( lifted ) << lifted.error().message;
			const auto emitted = cuda::emit_cuda( *lifted, options );
			EXPECT_TRUE( emitted ) << emitted.error().message;
			return *emitted;
		}

		std::string emit_parameters( std::string_view parameters, std::string_view body,
		    std::string_view target = "sm_80", cuda::emit_options options = {} )
		{
			const auto text = ".version 9.5\n.target " + std::string( target )
			    + "\n.address_size 64\n.visible .entry kernel("
			    + std::string( parameters ) + ")\n{\n" + std::string( registers )
			    + std::string( body ) + "\n}\n";
			const auto parsed = ptx::parse_module( text );
			EXPECT_TRUE( parsed ) << parsed.error().message;
			const auto lifted = ptx::lift( *parsed );
			EXPECT_TRUE( lifted ) << lifted.error().message;
			const auto emitted = cuda::emit_cuda( *lifted, options );
			EXPECT_TRUE( emitted ) << emitted.error().message;
			return *emitted;
		}

		void expect_contains( std::string_view output, std::string_view expected )
		{
			EXPECT_NE( output.find( expected ), std::string_view::npos )
			    << expected << "\nin:\n"
			    << output;
		}

		template <typename Node>
		const Node& node( const ir::kernel& kernel, ir::expression_id id )
		{
			const auto* value
			    = std::get_if<Node>( &kernel.expressions.at( id.index ).operation );
			EXPECT_NE( value, nullptr );
			return *value;
		}

		TEST( MemoryDecode, RejectsUnsupportedAndConflictingQualifiersAtTheirSpans )
		{
			const std::pair<std::string_view, std::string_view> modifiers[]{
			    { "ld.global.volatile.cg.u32 %a, [%x];", ".cg" },
			    { "ld.weak.global.cs.nc.u32 %a, [%x];", ".nc" },
			    { "ld.global.nc.lu.u32 %a, [%x];", ".lu" },
			    { "ld.global.nc.ca.cs.u32 %a, [%x];", ".cs" },
			    { "ld.global.nc.v2.cg.u32 {%a,%b}, [%x];", ".cg" },
			    { "ld.global.lu.nc.u32 %a, [%x];", ".nc" },
			    { "ld.param.nc.u32 %a, [n];", ".nc" },
			    { "ld.param.ca.cg.u32 %a, [n];", ".cg" },
			    { "ld.param::entry.cg.nc.u32 %a, [n];", ".nc" },
			    { "ld.weak.param.cs.volatile.u32 %a, [n];", ".volatile" },
			    { "ld.param::entry.acquire.gpu.u32 %a, [n];", ".acquire" },
			    { "ld.param.L1::evict_first.u32 %a, [n];", ".L1::evict_first" },
			    { "ld.param::entry.L2::64B.u32 %a, [n];", ".L2::64B" },
			    { "ld.param.L2::cache_hint.u32 %a, [n], %x;", ".L2::cache_hint" },
			    { "ld.volatile.param.u32 %a, [n];", ".param" },
			    { "ld.mmio.relaxed.sys.global.v2.u32 {%a, %b}, [%x];", ".v2" },
			    { "ld.mmio.acquire.sys.shared.u32 %a, [%x];", ".mmio" },
			    { "ld.global.v16.u32 %a, [%x];", ".v16" },
			    { "ld.global.v2.cg.u32 {%a, %b}, [%x];", ".cg" },
			    { "ld.global.wb.u32 %a, [%x];", ".wb" },
			    { "ld.shared.nc.u32 %a, [%b];", ".nc" },
			    { "ld.shared.u32.proxy::readonly %a, [%x];", ".proxy::readonly" },
			    { "ld.weak.u32.proxy::readonly %a, [%x];", ".proxy::readonly" },
			    { "ld.nc.u32 %a, [%x];", ".nc" },
			    { "ld.relaxed.cta.local.u32 %a, [%x];", ".relaxed" },
			    { "ld.acquire.gpu.const.u32 %a, [%x];", ".acquire" },
			    { "ld.volatile.const.u32 %a, [%x];", ".volatile" },
			    { "ld.global.shared.u32 %a, [%x];", ".shared" },
			    { "st.const.u32 [%x], %a;", ".const" },
			    { "st.release.sys.local.u32 [%x], %a;", ".release" },
			    { "st.weak.param.release.sys.u32 [n], %a;", ".release" },
			    { "isspacep.global.u64 %p, %x;", ".u64" },
			    { "st.global.cv.u32 [%x], %a;", ".cv" },
			    { "st.global.acquire.gpu.u32 [%x], %a;", ".acquire" },
			    { "st.global.nc.u32 [%x], %a;", ".nc" },
			    { "st.mmio.release.sys.L2::cache_hint.u32 [%x], %a, %y;",
			        ".L2::cache_hint" },
			};
			for ( const auto& [ body, modifier ] : modifiers )
			{
				SCOPED_TRACE( body );
				expect_parse_error( body, modifier,
				    "unsupported modifier '" + std::string( modifier ) + "'" );
			}
			expect_parse_error( "ld.global.relaxed.u32 %a, [%x];",
			    "ld.global.relaxed.u32", "expected scope in 'ld.global.relaxed.u32'" );
			expect_parse_error( "st.global.release %a, [%x];", "st.global.release",
			    "expected scope in 'st.global.release'" );
			expect_parse_error(
			    "isspacep %p, %x;", "isspacep", "expected memory space in 'isspacep'" );
		}

		TEST( MemoryDecode, ScalarTuplesRetainTheLaneAndDoNotBecomeVectorTransfers )
		{
			EXPECT_EQ( emit( "ld.param.u64 {%x}, [n]; ldu.global.u32 {%a}, [%x]; "
			                 "st.global.u32 [%x], {%a}; ld.global.u32 {%b}, [%x]; "
			                 "st.global.u32 [%x], {7};" ),
			    emit( "ld.param.u64 %x, [n]; ldu.global.u32 %a, [%x]; "
			          "st.global.u32 [%x], %a; ld.global.u32 %b, [%x]; "
			          "st.global.u32 [%x], 7;" ) );
			EXPECT_EQ( emit( "ld.shared::cluster.u32 {%a}, [%x]; "
			                 "st.shared::cluster.u32 [%x], {%a};",
			               "sm_90" ),
			    emit( "ld.shared::cluster.u32 %a, [%x]; "
			          "st.shared::cluster.u32 [%x], %a;",
			        "sm_90" ) );
			expect_parse_error( "ld.global.b32 {_}, [%x];", "_",
			    "sink symbol '_' is not allowed here" );
			expect_parse_error( "ld.global.b32 {%a,%b}, [%x];", "{%a,%b",
			    "expected 1 vector elements" );
		}

		TEST( MemoryDecode, ParsesVectorOperandsWithExactElementCounts )
		{
			expect_parse_error( "ld.global.v4.u32 {%a, %b}, [%x];", "{%a, %b}",
			    "expected 4 vector elements" );
			expect_parse_error( "st.global.v2.u32 [%x], {%a, _};", "_",
			    "sink symbol '_' is not allowed here" );
			expect_parse_error( "ld.global.v2.u32 %a, [%x];", "%a", "expected '{'" );
			const auto parsed = ptx::parse_module(
			    module_text( "ld.global.cs.v4.b16 {%h, %g, %h, %g}, [%x+16];\n"
			                 "st.weak.global.v2.f32 [%x], {%f, %a};" ) );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			const auto& instructions = parsed->entries.front().instructions;
			const auto& loaded
			    = std::get<ptx::vector_load>( instructions[ 0 ].operation );
			EXPECT_EQ( loaded.access, ptx::load_access::cache_streaming );
			EXPECT_EQ( loaded.destination.count, 4 );
			EXPECT_EQ( loaded.address.offset, 16 );
			const auto& stored
			    = std::get<ptx::vector_store>( instructions[ 1 ].operation );
			EXPECT_EQ( stored.access, ptx::store_access::weak );
			EXPECT_EQ( stored.source.lanes.count, 2 );
		}

		TEST( MemoryLift, ChecksMaskedWidthsAndLiteralTypes )
		{
			expect_parse_error( "ld.global.v4.u32 {%a,_,%b,_}, [%x];", "_",
			    "sink symbol '_' is not allowed here" );
			expect_parse_error( "st.global.v2.u32 [%x], {1,2,3};", "{1,2,3",
			    "expected 2 vector elements" );
			expect_lift_error( "ld.global.v4.u64 {_,_,_,_}, [%x];", "{_,_,_,_}",
			    "memory vector cannot consist entirely of sinks", "9.5", "sm_120" );
			expect_lift_error( "st.v8.b32 [%x], {_,_,_,_,_,_,_,_};",
			    "{_,_,_,_,_,_,_,_}", "memory vector cannot consist entirely of sinks",
			    "9.5", "sm_120" );
			expect_lift_error( "st.shared.v4.u64 [%a], {_,1,_,2};", "st.shared.v4.u64",
			    "'st.shared.v4.u64' does not support type .u64", "9.5", "sm_120" );
			expect_lift_error( "ld.global.v8.s32 {_,%a,_,%x,_,_,_,_}, [%y];", "%x",
			    "vector elements must have the same size", "9.5", "sm_120" );
			expect_lift_error( "st.global.v2.f32 [%x], {%a,17};", "17",
			    "integer literals cannot be used as floating-point operands" );
			expect_lift_error( "st.global.v2.s32 [%x], {1.0,%a};", "1.0",
			    "floating-point literals require a floating-point or bit-size "
			    "instruction type" );
			expect_lift_error( "st.global.L2::evict_last.v4.b64 [%x], {_,17,_,_};",
			    "17", "L2 eviction requires register operands", "9.5", "sm_120" );
		}

		TEST( MemoryLift, CompactsLiveLanesAndPreservesTypedStoreBits )
		{
			const auto kernel = lift_kernel(
			    "ld.global.v8.s32 {_,%x,_,_,%y,_,_,_}, [%x];\n"
			    "st.v8.b32 [%x], {0,_,3,_,5,6,_,%a};\n"
			    "st.global.v4.s8 [%x], {-1,-2,3,4};\n"
			    "st.global.v4.f32 [%x], {1.0,2.0,0f3f800000,0f80000000};",
			    "sm_120" );
			const auto& load
			    = std::get<ir::vector_load>( kernel.statements[ 0 ].operation );
			EXPECT_EQ( load.count, 8 );
			EXPECT_EQ( load.sinks, 0xed );
			EXPECT_EQ( load.destinations[ 1 ].index, 5u );
			const auto& extended = node<ir::sign_extend>( kernel, load.values[ 1 ] );
			EXPECT_EQ( node<ir::vector_element>( kernel, extended.value ).index, 1 );
			const auto& mixed
			    = std::get<ir::vector_store>( kernel.statements[ 1 ].operation );
			EXPECT_EQ( mixed.count, 8 );
			EXPECT_EQ( mixed.sinks, 0x4a );
			EXPECT_EQ( node<ir::constant>( kernel, mixed.values[ 1 ] ).value, 3u );
			const auto& bytes
			    = std::get<ir::vector_store>( kernel.statements[ 2 ].operation );
			EXPECT_EQ( node<ir::constant>( kernel, bytes.values[ 1 ] ).value, 254u );
			const auto& floats
			    = std::get<ir::vector_store>( kernel.statements[ 3 ].operation );
			EXPECT_EQ(
			    node<ir::constant>( kernel, floats.values[ 1 ] ).value, 0x40000000u );
			EXPECT_EQ(
			    node<ir::constant>( kernel, floats.values[ 3 ] ).value, 0x80000000u );
		}

		TEST( MemoryRender, PreservesMaskedTransactionsAndCanonicalCacheOrder )
		{
			const auto output = emit( "@%p ld.global.nc.cg.L2::cache_hint.v8.b32 "
			                          "{_,%a,_,%b,_,_,_,_}, [%x], %y;\n"
			                          "st.release.gpu.global.L2::evict_last.v8.b32 "
			                          "[%x], {_,%a,_,%b,_,_,_,_};\n"
			                          "ld.global.v4.b64 {_,_,%y,_}, [%x];\n"
			                          "st.global.v4.b64 [%x], {_,_,%y,_};",
			    "sm_120" );
			expect_contains( output,
			    "ld.global.cg.nc.L2::cache_hint.v8.b32 {_, %0, _, %1, _, _, _, _}, "
			    "[%2], %3;" );
			expect_contains( output,
			    "st.release.gpu.global.L2::evict_last.v8.b32 [%0], {_, %1, _, %2, _, "
			    "_, _, _};" );
			expect_contains( output, "ld.global.v4.b64 {_, _, %0, _}, [%1];" );
			expect_contains( output, "st.global.v4.b64 [%0], {_, _, %1, _};" );
			for ( const std::string cache : { "ca", "cg", "cs" } )
			{
				EXPECT_EQ( emit( "ld.global.nc." + cache + ".u32 %a, [%x];" ),
				    emit( "ld.global." + cache + ".nc.u32 %a, [%x];" ) );
			}
		}

		TEST( MemoryLift, PreservesUsedBytesWithoutChangingRegisterExtension )
		{
			const auto kernel = lift_kernel(
			    ".pragma \"used_bytes_mask 0x1\"; ld.global.s8 %a, [%x];\n"
			    ".pragma \"used_bytes_mask 0x7\"; ld.v2.u32 {%b,%c}, [%x];" );
			const auto& byte
			    = std::get<ir::vector_load>( kernel.statements[ 0 ].operation );
			EXPECT_EQ( byte.hints.used_bytes_mask, 1u );
			const auto& extended = node<ir::sign_extend>( kernel, byte.values[ 0 ] );
			EXPECT_EQ(
			    kernel.expressions.at( extended.value.index ).type, ir::width::b16 );
			const auto& vector
			    = std::get<ir::vector_load>( kernel.statements[ 1 ].operation );
			EXPECT_EQ( vector.hints.used_bytes_mask, 7u );
			EXPECT_EQ( vector.count, 2 );
			expect_lift_error(
			    ".pragma \"used_bytes_mask 0x1\"; ld.global.v2.u32 {%a,%y}, [%x];",
			    "%y", "vector elements must have the same size" );

			const auto text = module_text( "ld.param.u32 %a, [n];" );
			auto parsed = ptx::parse_module( text );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			auto& instruction = parsed->entries.front().instructions.front();
			std::get<ptx::load>( instruction.operation ).hints.used_bytes_mask = 1;
			const auto lifted = ptx::lift( *parsed );
			ASSERT_FALSE( lifted );
			expect_span( lifted.error(), text, "[n]",
			    "used_bytes_mask requires a global or generic load" );
		}

		TEST( MemoryDecode, AcceptsQualifiersBeforeOrAfterTheSpace )
		{
			const auto parsed = ptx::parse_module(
			    module_text( "ld.relaxed.sys.global.u32 %a, "
			                 "[%x];\nld.global.acquire.cta.u32 %a, [%x];\n"
			                 "st.volatile.global.u8 [%x], "
			                 "%a;\nst.global.release.gpu.u64 [%x], %y;" ) );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			const auto& instructions = parsed->entries.front().instructions;
			EXPECT_EQ( std::get<ptx::load>( instructions[ 0 ].operation ).access,
			    ptx::load_access::relaxed_sys );
			EXPECT_EQ( std::get<ptx::load>( instructions[ 1 ].operation ).access,
			    ptx::load_access::acquire_cta );
			EXPECT_EQ( std::get<ptx::store>( instructions[ 2 ].operation ).access,
			    ptx::store_access::volatile_access );
			EXPECT_EQ( std::get<ptx::store>( instructions[ 3 ].operation ).access,
			    ptx::store_access::release_gpu );
		}

		TEST( MemoryLift, EnforcesTypesVersionsAndTargets )
		{
			expect_lift_error( "ld.local.v4.u64 {%x, %y, %x, %y}, [%x];",
			    "ld.local.v4.u64", "'ld.local.v4.u64' does not support type .u64" );
			expect_lift_error( "ld.global.v4.u64 {%x, %y, %x, %y}, [%x];",
			    "ld.global.v4.u64", "'ld.global.v4.u64' requires sm_100 or newer" );
			expect_lift_error( "ld.const.v4.f64 {%w, %w, %w, %w}, [%x];",
			    "ld.const.v4.f64", "'ld.const.v4.f64' does not support type .f64" );
			expect_lift_error( "ld.global.f16 %h, [%x];", "ld.global.f16",
			    "'ld.global.f16' does not support type .f16" );
			expect_lift_error( "ld.param.v4.u64 {%x, %y, %x, %y}, [n];",
			    "ld.param.v4.u64", "'ld.param.v4.u64' does not support type .u64" );
			expect_lift_error( "st.shared.v4.f64 [%a], {%w, %w, %w, %w};",
			    "st.shared.v4.f64", "'st.shared.v4.f64' does not support type .f64" );
			expect_lift_error( "ld.shared::cta.u32 %a, [%b];", "ld.shared::cta.u32",
			    "'ld.shared::cta.u32' requires PTX 7.8 or newer", "7.7" );
			expect_lift_error( "atom.shared::cta.add.u32 %a, [%b], 1;",
			    "atom.shared::cta.add.u32",
			    "'atom.shared::cta.add.u32' requires PTX 7.8 or newer", "7.7" );
			expect_lift_error( "ld.u32 %a, [%x];", "ld.u32",
			    "'ld.u32' requires sm_20 or newer", "2.3", "sm_13" );
			expect_lift_error( "ld.volatile.local.u32 %a, [%x];",
			    "ld.volatile.local.u32",
			    "'ld.volatile.local.u32' requires PTX 9.1 or newer", "9.0" );
			expect_lift_error( "st.volatile.local.u32 [%x], %a;",
			    "st.volatile.local.u32",
			    "'st.volatile.local.u32' requires PTX 9.1 or newer", "9.0" );
			expect_lift_error( "cvta.const.u64 %x, %y;", "cvta.const.u64",
			    "'cvta.const.u64' requires PTX 3.1 or newer", "3.0", "sm_30" );
			expect_lift_error( "isspacep.const %p, %x;", "isspacep.const",
			    "'isspacep.const' requires PTX 3.1 or newer", "3.0", "sm_30" );
			expect_lift_error( "cvta.to.local.u32 %a, %b;", "cvta.to.local.u32",
			    "'cvta.to.local.u32' does not support type .u32" );
			expect_lift_error( "ld.global.relaxed.gpu.u32 %a, [%x];",
			    "ld.global.relaxed.gpu.u32",
			    "'ld.relaxed.gpu.global.u32' requires sm_70 or newer", "9.5", "sm_61" );
			expect_lift_error( "st.weak.global.u32 [%x], %a;", "st.weak.global.u32",
			    "'st.weak.global.u32' requires sm_70 or newer", "9.5", "sm_61" );
			expect_lift_error( "ld.global.cg.u32 %a, [%x];", "ld.global.cg.u32",
			    "'ld.global.cg.u32' requires sm_20 or newer", "2.3", "sm_13" );
			expect_lift_error( "st.global.v2.f64 [%x], {%w, %w};", "st.global.v2.f64",
			    "'st.global.v2.f64' requires sm_13 or newer", "2.3", "sm_12" );
			expect_lift_error( "ld.global.nc.v2.u32 {%a, %b}, [%x];",
			    "ld.global.nc.v2.u32",
			    "'ld.global.nc.v2.u32' requires PTX 3.1 or newer", "3.0", "sm_30" );
		}

		TEST( MemoryLift, ChecksVectorElementsAndParameterBounds )
		{
			expect_lift_error( "ld.global.v2.u32 {%a, %x}, [%x];", "%x",
			    "vector elements must have the same size" );
			expect_lift_error( "ld.global.v2.u32 {%f, %e}, [%x];", "%f",
			    "expected an integer or bit-size register of at least 32 bits" );
			expect_lift_error( "st.global.v2.u16 [%x], {%byte, %byte};", "%byte",
			    "expected an integer or bit-size register of at least 16 bits" );
			expect_lift_error( "ld.global.v2.f64 {%x, %w}, [%a];", "%a",
			    "expected a 64-bit address register" );
			expect_lift_error( "ld.param.v2.u32 {%a, %b}, [n+4];", "n",
			    "parameter load is outside the declared parameter" );
			expect_lift_error( "ld.param.v2.u64 {%x, %y}, [n];", "n",
			    "parameter load is outside the declared parameter" );
			expect_lift_error( "ld.shared.u32 %a, [%h];", "%h",
			    "expected an integer or bit-size register of at least 32 bits" );
			expect_lift_error( "st.local.v2.u32 [%f], {%a, %b};", "%f",
			    "expected an integer or bit-size register of at least 32 bits" );
			expect_lift_error( "atom.shared.add.u32 %a, [%h], %b;", "%h",
			    "expected an integer or bit-size register of at least 32 bits" );
			expect_lift_error(
			    "ld.u32 %a, [%b];", "%b", "expected a 64-bit address register" );
			expect_lift_error( "atom.or.b32 %a, [%b], %c;", "%b",
			    "expected a 64-bit address register" );
			expect_lift_error(
			    "isspacep.shared %p, %a;", "%a", "expected a 64-bit address register" );
			expect_lift_error( "cvta.local.u64 %x, 5;", "5",
			    "expected an address register or variable" );
			for ( const auto body : { "st.global.v2.f32 [%x], {%f, %a};",
			          "ld.global.v2.f32 {%x, %y}, [%x];",
			          "ld.param.v4.u16 {%a, %b, %c, %d}, [n];",
			          "ld.global.v2.u32 {%a, %a}, [%x];" } )
			{
				SCOPED_TRACE( body );
				lift_kernel( body );
			}
		}

		TEST( MemoryLift, LowersVectorsToOneAccessWithPerElementExtension )
		{
			const auto loaded = lift_kernel( "ld.global.v2.s16 {%a, %b}, [%x+8];" );
			const auto& vector
			    = std::get<ir::vector_load>( loaded.statements.back().operation );
			EXPECT_EQ( vector.element, ir::width::b16 );
			EXPECT_EQ( vector.count, 2 );
			EXPECT_EQ( vector.destinations[ 1 ].index, 1u );
			const auto& extended = node<ir::sign_extend>( loaded, vector.values[ 1 ] );
			EXPECT_EQ( node<ir::vector_element>( loaded, extended.value ).index, 1 );
			node<ir::add>( loaded, vector.address );

			const auto parameter = lift_kernel( "ld.param.v2.u16 {%a, %b}, [n+2];" );
			const auto& elements = std::get<ir::assign_elements>(
			    parameter.statements.back().operation );
			EXPECT_EQ( elements.count, 2 );
			const auto& widened
			    = node<ir::zero_extend>( parameter, elements.values[ 0 ] );
			const auto& shifted = node<ir::shift_right_logical>(
			    parameter, node<ir::truncate>( parameter, widened.value ).value );
			EXPECT_EQ( node<ir::constant>( parameter, shifted.amount ).value, 16u );
			const auto& second = node<ir::truncate>( parameter,
			    node<ir::zero_extend>( parameter, elements.values[ 1 ] ).value );
			EXPECT_EQ(
			    node<ir::constant>( parameter,
			        node<ir::shift_right_logical>( parameter, second.value ).amount )
			        .value,
			    32u );

			const auto stored
			    = lift_kernel( "st.global.cg.v4.u8 [%x], {%h, %g, %h, %g};" );
			const auto& vector_store
			    = std::get<ir::vector_store>( stored.statements.back().operation );
			EXPECT_EQ( vector_store.access, ir::memory_access::cache_global );
			EXPECT_EQ( stored.expressions.at( vector_store.values[ 3 ].index ).type,
			    ir::width::b8 );

			const auto literal = lift_kernel( "st.global.f32 [%x], 1.5;" );
			const auto& scalar
			    = std::get<ir::store>( literal.statements.back().operation );
			EXPECT_EQ( node<ir::constant>( literal, scalar.value ).value, 0x3fc00000u );
			const auto ordered = lift_kernel( "ld.acquire.sys.global.u8 %h, [%x];" );
			const auto& assigned
			    = std::get<ir::assign>( ordered.statements.back().operation );
			const auto& load = node<ir::load>(
			    ordered, node<ir::zero_extend>( ordered, assigned.value ).value );
			EXPECT_EQ( load.access, ir::memory_access::acquire );
			EXPECT_EQ( load.scope, ir::memory_scope::system );
		}

		TEST( MemoryRender, SpellsEachAccessWithAnIntrinsicOfTheSameQualifier )
		{
			expect_contains( emit( "ld.global.cg.u32 %a, [%x];" ),
			    "kd_r0 = __ldcg(static_cast<const "
			    "std::uint32_t*>(__cvta_global_to_generic(kd_r4)));" );
			expect_contains( emit( "ld.global.nc.f64 %w, [%x];" ),
			    "kd_r11 = __ldg(static_cast<const "
			    "std::uint64_t*>(__cvta_global_to_generic(kd_r4)));" );
			expect_contains( emit( "ld.volatile.global.u8 %h, [%x];" ),
			    "kd_r6 = static_cast<std::uint16_t>(*static_cast<const volatile "
			    "std::uint8_t*>(__cvta_global_to_generic(kd_r4)));" );
			expect_contains( emit( "ld.relaxed.gpu.global.u64 %x, [%y];" ),
			    "kd_r4 = "
			    "__nv_atomic_load_n(static_cast<std::uint64_t*>(__cvta_global_to_"
			    "generic("
			    "kd_r5)), __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE);" );
			expect_contains( emit( "st.release.cta.global.u32 [%x], %a;" ),
			    "__nv_atomic_store_n(static_cast<std::uint32_t*>(__cvta_global_to_"
			    "generic(kd_r4)), kd_r0, __NV_ATOMIC_RELEASE, "
			    "__NV_THREAD_SCOPE_BLOCK);" );
			expect_contains( emit( "st.global.wt.u16 [%x], %a;" ),
			    "__stwt(static_cast<std::uint16_t*>(__cvta_global_to_generic(kd_r4)), "
			    "static_cast<std::uint16_t>(kd_r0));" );
			expect_contains( emit( "st.volatile.global.u16 [%x], %h;" ),
			    "*static_cast<volatile "
			    "std::uint16_t*>(__cvta_global_to_generic(kd_r4)) = kd_r6;" );
			expect_contains( emit( "ld.weak.global.u32 %a, [%x];" ),
			    "kd_r0 = *static_cast<const "
			    "std::uint32_t*>(__cvta_global_to_generic(kd_r4));" );
		}

		TEST( MemoryRender, SharesTypedWindowHelpersWithoutChangingAccessQualifiers )
		{
			const auto parsed = ptx::parse_module( module_text(
			    "ld.param.u64 %x, [n];\ncvta.to.global.u64 %y, %x;\n"
			    "ld.volatile.global.u32 %a, [%y];\nst.volatile.global.u32 [%y], %a;\n"
			    "ld.global.nc.v2.u32 {%b, %c}, [%y];\nst.global.v2.u32 [%y], {%b, "
			    "%c};\n"
			    "ld.global.L1::evict_last.u32 %d, [%y];\n"
			    "st.release.cta.global.u32 [%y], %d;\n"
			    "atom.global.add.u32 %a, [%y], %b;\nst.u32 [%x], %a;\nret;" ) );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			auto lifted = ptx::lift( *parsed );
			ASSERT_TRUE( lifted ) << lifted.error().message;
			lifted->kernels.front().name = "kd_global";
			const auto output = cuda::emit_cuda( *lifted, { .readable = true } );
			ASSERT_TRUE( output ) << output.error().message;
			expect_contains( *output,
			    "template <typename T>\nstatic __device__ inline T* "
			    "kdx_global(std::uint64_t address)\n{\n"
			    "    return static_cast<T*>(__cvta_global_to_generic(address));" );
			expect_contains( *output,
			    "std::uint64_t kdx_to_global(std::uint64_t address)\n{\n"
			    "    return static_cast<std::uint64_t>(__cvta_generic_to_global("
			    "reinterpret_cast<const void*>(address)));" );
			EXPECT_EQ( output->find( "__cvta_global_to_generic" ),
			    output->rfind( "__cvta_global_to_generic" ) );
			EXPECT_FALSE( output->contains( "__cvta_shared" ) );
			expect_contains( *output, "kdx_to_global(kdx_p0)" );
			expect_contains( *output, "*kdx_global<const volatile std::uint32_t>(" );
			expect_contains( *output, "*kdx_global<volatile std::uint32_t>(" );
			expect_contains( *output, "__ldg(kdx_global<const uint2>(" );
			expect_contains( *output, "*kdx_global<uint2>(" );
			expect_contains( *output,
			    "cuda::ptx::ld_L1_evict_last(cuda::ptx::space_global, "
			    "kdx_global<const std::uint32_t>(" );
			expect_contains(
			    *output, "__nv_atomic_store_n(kdx_global<std::uint32_t>(" );
			expect_contains( *output, "__NV_ATOMIC_RELEASE, __NV_THREAD_SCOPE_BLOCK)" );
			expect_contains( *output, "atomicAdd(kdx_global<unsigned int>(" );
			expect_contains( *output, "*reinterpret_cast<std::uint32_t*>(" );

			const auto flat = cuda::emit_cuda( *lifted, { .readable = false } );
			ASSERT_TRUE( flat ) << flat.error().message;
			EXPECT_FALSE( flat->contains( "kdx_global<" ) );
			EXPECT_FALSE( flat->contains( "kdx_to_global(" ) );
			expect_contains( *flat,
			    "static_cast<std::uint64_t>(__cvta_generic_to_global("
			    "reinterpret_cast<const void*>(kdx_r4)))" );
			expect_contains( *flat,
			    "*static_cast<const volatile std::uint32_t*>("
			    "__cvta_global_to_generic(kdx_r5))" );
		}

		TEST( MemoryRender, KeepsConversionsDistinctAcrossWindows )
		{
			const auto parsed = ptx::parse_module(
			    module_text( "ld.param.u64 %x, [n];\ncvta.to.shared.u64 %y, %x;\n"
			                 "ld.shared.u32 %a, [%y];\nld.local.u32 %b, [%x];\n"
			                 "ld.const.u32 %c, [%x];\nst.shared.u32 [%y], %b;\n"
			                 "st.local.u32 [%x], %c;\nst.u32 [%x], %a;\nret;" ) );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			const auto lifted = ptx::lift( *parsed );
			ASSERT_TRUE( lifted ) << lifted.error().message;
			const auto output = cuda::emit_cuda( *lifted, { .readable = true } );
			ASSERT_TRUE( output ) << output.error().message;
			expect_contains( *output, "kd_to_shared(kd_p0)" );
			expect_contains( *output,
			    "__cvta_generic_to_shared(reinterpret_cast<const void*>(address))" );
			for ( const std::string space : { "shared", "local", "constant" } )
			{
				expect_contains(
				    *output, "*kd_" + space + "<const std::uint32_t>(" );
				expect_contains( *output,
				    "T* kd_" + space
				        + "(std::uint64_t address)\n{\n"
				          "    return static_cast<T*>(__cvta_"
				        + space + "_to_generic(address));" );
			}
			EXPECT_FALSE( output->contains( "__cvta_global" ) );
			EXPECT_FALSE( output->contains( "__cvta_generic_to_local" ) );
			EXPECT_FALSE( output->contains( "__cvta_generic_to_constant" ) );
		}

		TEST( MemoryRender, SpellsVectorsAsOneAlignedVectorAccess )
		{
			expect_contains( emit( "ld.global.nc.v4.u32 {%a, %b, %c, %d}, [%x+16];" ),
			    "{ const uint4 kd_vector = __ldg(static_cast<const "
			    "uint4*>(__cvta_global_to_generic("
			    "kd_r4 + std::uint64_t{16ull}))); kd_r0 = kd_vector.x; kd_r1 = "
			    "kd_vector.y; "
			    "kd_r2 = kd_vector.z; kd_r3 = kd_vector.w; };" );
			expect_contains( emit( "@!%p ld.global.v2.s8 {%h, %g}, [%x];" ),
			    "{ const uchar2 kd_vector = *static_cast<const "
			    "uchar2*>(__cvta_global_to_generic(kd_r4));" );
			expect_contains( emit( "st.global.wt.v2.u64 [%x], {%x, %y};" ),
			    "__stwt(static_cast<ulonglong2*>(__cvta_global_to_generic(kd_r4)), "
			    "make_ulonglong2(kd_r4, kd_r5));" );
			expect_contains( emit( "st.global.v4.b16 [%x], {%a, %b, %a, %b};" ),
			    "*static_cast<ushort4*>(__cvta_global_to_generic(kd_r4)) = "
			    "make_ushort4("
			    "static_cast<std::uint16_t>(kd_r0), static_cast<std::uint16_t>(kd_r1), "
			    "static_cast<std::uint16_t>(kd_r0), "
			    "static_cast<std::uint16_t>(kd_r1));" );
			expect_contains( emit( "ld.param.v2.u8 {%h, %g}, [n+6];" ),
			    "{ kd_r6 = static_cast<std::uint16_t>(static_cast<std::uint8_t>(kd_p0 "
			    ">> 48u)); "
			    "kd_r7 = static_cast<std::uint16_t>(static_cast<std::uint8_t>(kd_p0 >> "
			    "56u)); };" );
		}

		TEST( MemoryDecode, DecodesWindowGenericAndSubQualifiedSpaces )
		{
			const auto parsed = ptx::parse_module(
			    module_text( "ld.shared::cta.u32 %a, [%b+4];\nld.u32 %a, [%x];\n"
			                 "st.local.v2.u32 [%x], {%a, %b};\nld.const.u64 %x, [%a];\n"
			                 "cvta.to.shared.u64 %x, %y;\ncvta.local.u64 %x, %y;\n"
			                 "isspacep.const %p, %x;\natom.inc.u32 %a, [%x], %b;\n"
			                 "red.shared::cta.add.u64 [%a], %x;" ) );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			const auto& instructions = parsed->entries.front().instructions;
			const auto& shared = std::get<ptx::load>( instructions[ 0 ].operation );
			EXPECT_EQ( shared.space, ptx::memory_space::shared );
			EXPECT_TRUE( shared.cta_qualifier );
			EXPECT_EQ( shared.address.offset, 4 );
			EXPECT_EQ( std::get<ptx::load>( instructions[ 1 ].operation ).space,
			    ptx::memory_space::generic );
			EXPECT_EQ( std::get<ptx::vector_store>( instructions[ 2 ].operation ).space,
			    ptx::memory_space::local );
			EXPECT_EQ( std::get<ptx::load>( instructions[ 3 ].operation ).space,
			    ptx::memory_space::constant );
			const auto& to_shared
			    = std::get<ptx::convert_address>( instructions[ 4 ].operation );
			EXPECT_EQ( to_shared.space, ptx::memory_space::shared );
			EXPECT_FALSE( to_shared.to_generic );
			EXPECT_FALSE( to_shared.cta_qualifier );
			const auto& from_local
			    = std::get<ptx::convert_address>( instructions[ 5 ].operation );
			EXPECT_EQ( from_local.space, ptx::memory_space::local );
			EXPECT_TRUE( from_local.to_generic );
			EXPECT_EQ( std::get<ptx::register_id>( from_local.source.value ),
			    ptx::register_id{ 5 } );
			EXPECT_EQ( std::get<ptx::space_test>( instructions[ 6 ].operation ).space,
			    ptx::memory_space::constant );
			EXPECT_EQ( std::get<ptx::atomic>( instructions[ 7 ].operation ).space,
			    ptx::memory_space::generic );
			const auto& reduction
			    = std::get<ptx::atomic>( instructions[ 8 ].operation );
			EXPECT_EQ( reduction.space, ptx::memory_space::shared );
			EXPECT_TRUE( reduction.cta_qualifier );
		}

		TEST( MemoryLift, ZeroExtendsWindowRegistersAndKeepsSpaces )
		{
			const auto shared = lift_kernel( "ld.shared.u32 %a, [%b+4];" );
			const auto& assigned
			    = std::get<ir::assign>( shared.statements.back().operation );
			const auto& load = node<ir::load>( shared, assigned.value );
			EXPECT_EQ( load.space, ir::address_space::shared );
			const auto& sum = node<ir::add>( shared, load.address );
			EXPECT_EQ( shared.expressions.at( sum.left.index ).type, ir::width::b64 );
			node<ir::zero_extend>( shared, sum.left );
			EXPECT_EQ( node<ir::constant>( shared, sum.right ).value, 4u );

			const auto local = lift_kernel( "st.local.u16 [%x], %a;" );
			const auto& stored
			    = std::get<ir::store>( local.statements.back().operation );
			EXPECT_EQ( stored.space, ir::address_space::local );
			node<ir::variable_read>( local, stored.address );

			const auto generic = lift_kernel( "ld.v2.u32 {%a, %b}, [%x];" );
			EXPECT_EQ(
			    std::get<ir::vector_load>( generic.statements.back().operation ).space,
			    ir::address_space::generic );

			const auto test = lift_kernel( "isspacep.shared::cta %p, %x;" );
			const auto& query = node<ir::space_test>(
			    test, std::get<ir::assign>( test.statements.back().operation ).value );
			EXPECT_EQ( query.space, ir::address_space::shared );

			const auto constant = lift_kernel( "cvta.const.u64 %x, %y;" );
			const auto& converted = node<ir::space_to_generic>( constant,
			    std::get<ir::assign>( constant.statements.back().operation ).value );
			EXPECT_EQ( converted.space, ir::address_space::constant );

			const auto atomic = lift_kernel( "atom.shared.cas.b64 %x, [%a], %x, %y;" );
			const auto& swap = std::get<ir::atomic_compare_exchange>(
			    atomic.statements.back().operation );
			EXPECT_EQ( swap.space, ir::address_space::shared );
			node<ir::zero_extend>( atomic, swap.address );
		}

		TEST( MemoryLift, ChecksVariableSpacesAgainstTheAccess )
		{
			const std::string declarations
			    = ".shared .align 8 .b8 buffer[16];\n.local .align 4 .b8 scratch[8];\n";
			const auto shared
			    = lift_kernel( declarations + "ld.shared.u32 %a, [buffer+4];" );
			const auto& assigned
			    = std::get<ir::assign>( shared.statements.back().operation );
			const auto& load = node<ir::load>( shared, assigned.value );
			EXPECT_EQ( load.space, ir::address_space::shared );
			const auto& sum = node<ir::add>( shared, load.address );
			node<ir::symbol_address>( shared, sum.left );
			lift_kernel( declarations + "cvta.shared.u64 %x, buffer;" );
			lift_kernel( declarations + "atom.shared.add.u32 %a, [buffer], 1;" );
			lift_kernel( declarations + "st.local.v2.u32 [scratch], {%a, %b};" );
			const std::array<std::array<std::string_view, 3>, 3> errors{ {
			    { "ld.local.u32 %a, [buffer];", "buffer",
			        "variable is not in the .local state space" },
			    { "ld.u32 %a, [scratch];", "scratch",
			        "generic addressing of a variable is not supported" },
			    { "cvta.local.u64 %x, buffer;", "buffer",
			        "variable is not in the .local state space" },
			} };
			for ( const auto& [ body, name, message ] : errors )
			{
				SCOPED_TRACE( body );
				const auto text = module_text( declarations + std::string( body ) );
				const auto parsed = ptx::parse_module( text );
				ASSERT_TRUE( parsed ) << parsed.error().message;
				const auto lifted = ptx::lift( *parsed );
				ASSERT_FALSE( lifted );
				EXPECT_EQ( lifted.error().message, message );
				EXPECT_EQ( lifted.error().span.offset, text.rfind( name ) );
				EXPECT_EQ( lifted.error().span.length, name.size() );
			}
		}

		TEST( MemoryRender, SpellsWindowsWithCudaAddressConversions )
		{
			expect_contains( emit( "ld.shared.u32 %a, [%b];" ),
			    "kd_r0 = *static_cast<const std::uint32_t*>(__cvta_shared_to_generic("
			    "static_cast<std::uint64_t>(kd_r1)));" );
			expect_contains( emit( "ld.volatile.local.u8 %h, [%x];" ),
			    "*static_cast<const volatile "
			    "std::uint8_t*>(__cvta_local_to_generic(kd_r4))" );
			expect_contains( emit( "ld.const.u64 %x, [%y];" ),
			    "kd_r4 = *static_cast<const std::uint64_t*>("
			    "__cvta_constant_to_generic(kd_r5));" );
			expect_contains( emit( "ld.acquire.cta.shared.u64 %x, [%y];" ),
			    "kd_r4 = __nv_atomic_load_n(static_cast<std::uint64_t*>("
			    "__cvta_shared_to_generic(kd_r5)), __NV_ATOMIC_ACQUIRE, "
			    "__NV_THREAD_SCOPE_BLOCK);" );
			expect_contains( emit( "st.u32 [%x], %a;" ),
			    "*reinterpret_cast<std::uint32_t*>(kd_r4) = kd_r0;" );
			expect_contains( emit( "ld.v2.u32 {%a, %b}, [%x];" ),
			    "{ const uint2 kd_vector = *reinterpret_cast<const uint2*>(kd_r4);" );
			expect_contains( emit( "cvta.to.shared.u64 %x, %y;" ),
			    "kd_r4 = static_cast<std::uint64_t>(__cvta_generic_to_shared("
			    "reinterpret_cast<const void*>(kd_r5)));" );
			expect_contains( emit( "cvta.local.u64 %x, %y;" ),
			    "kd_r4 = "
			    "reinterpret_cast<std::uint64_t>(__cvta_local_to_generic(kd_r5));" );
			expect_contains( emit( "isspacep.const %p, %x;" ),
			    "kd_r12 = (__isConstant(reinterpret_cast<const void*>(kd_r4)) != "
			    "0u);" );
			expect_contains( emit( "isspacep.global %p, %x;" ), "(__isGlobal(" );
			expect_contains( emit( "isspacep.shared %p, %x;" ), "(__isShared(" );
			expect_contains( emit( "isspacep.local %p, %x;" ), "(__isLocal(" );
		}

		TEST( MemoryDecode, AcceptsOnlyCacheHintsCudaCanSpell )
		{
			const std::pair<std::string_view, std::string_view> modifiers[]{
			    { "ld.global.L2::evict_unchanged.u32 %a, [%x];",
			        ".L2::evict_unchanged" },
			    { "ld.global.L2::64B.L2::128B.u32 %a, [%x];", ".L2::128B" },
			    { "ld.global.L2::256B.L2::64B.u32 %a, [%x];", ".L2::64B" },
			    { "ld.shared.L2::64B.u32 %a, [%x];", ".L2::64B" },
			    { "ld.global.ca.nc.L1::evict_last.u32 %a, [%x];", ".L1::evict_last" },
			    { "st.global.L2::64B.u32 [%x], %a;", ".L2::64B" },
			    { "ld.volatile.global.L2::cache_hint.u32 %a, [%x], %y;",
			        ".L2::cache_hint" },
			    { "ld.volatile.L1::evict_first.u32 %a, [%x];", ".L1::evict_first" },
			    { "ld.shared.L1::evict_last.u32 %a, [%b];", ".L1::evict_last" },
			    { "ld.global.L2::evict_last.v4.u32 {%a,%b,%c,%d}, [%x];",
			        ".L2::evict_last" },
			    { "st.L2::evict_normal.v2.u64 [%x], {%x,%y};", ".L2::evict_normal" },
			    { "st.L2::evict_first.L2::evict_last.v4.u64 [%x], {%x,%y,%x,%y};",
			        ".L2::evict_last" },
			    { "ld.global.L1::evict_last.L1::evict_first.u32 %a, [%x];",
			        ".L1::evict_first" },
			    { "st.global.L2::256B.u32 [%x], %a;", ".L2::256B" },
			    { "st.global.wt.L1::no_allocate.u32 [%x], %a;", ".L1::no_allocate" },
			    { "st.global.v16.u32 [%x], {%a, %b};", ".v16" },
			    { "ldu.shared.u32 %a, [%b];", ".shared" },
			    { "ldu.global.weak.u32 %a, [%x];", ".weak" },
			};
			for ( const auto& [ body, modifier ] : modifiers )
			{
				SCOPED_TRACE( body );
				expect_parse_error( body, modifier,
				    "unsupported modifier '" + std::string( modifier ) + "'" );
			}
			expect_parse_error(
			    "ldu.global.b256 %x, [%x];", ".b256", "unknown type '.b256'" );
		}

		TEST( MemoryDecode, ParsesHintsAndTheirCachePolicyOperand )
		{
			const auto parsed = ptx::parse_module( module_text(
			    "ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.s8 %a, "
			    "[%x+4], %y;\nst.weak.global.L2::cache_hint.L1::evict_last.u16 "
			    "[%x], %h, %y;\nldu.v4.f32 {%f, %e, %f, %e}, [%x];" ) );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			const auto& instructions = parsed->entries.front().instructions;
			const auto& loaded = std::get<ptx::load>( instructions[ 0 ].operation );
			EXPECT_EQ( loaded.access, ptx::load_access::non_coherent );
			EXPECT_EQ( loaded.hints.level1, ptx::level1_eviction::no_allocate );
			EXPECT_EQ( loaded.hints.prefetch_size, 256u );
			ASSERT_TRUE( loaded.hints.policy );
			EXPECT_EQ(
			    std::get<ptx::register_id>( loaded.hints.policy->value ).index, 5u );
			const auto& stored = std::get<ptx::store>( instructions[ 1 ].operation );
			EXPECT_EQ( stored.access, ptx::store_access::weak );
			EXPECT_EQ( stored.hints.level1, ptx::level1_eviction::evict_last );
			EXPECT_TRUE( stored.hints.policy );
			const auto& uniform
			    = std::get<ptx::vector_load>( instructions[ 2 ].operation );
			EXPECT_TRUE( uniform.uniform );
			EXPECT_EQ( uniform.space, ptx::memory_space::generic );
			expect_parse_error(
			    "ld.global.L2::cache_hint.u32 %a, [%x] %y;", "%y", "expected ','" );
		}

		TEST( MemoryLift, ChecksHintRequirementsAndThePolicyWidth )
		{
			expect_lift_error( "ld.global.L1::evict_last.u32 %a, [%x];",
			    "ld.global.L1::evict_last.u32",
			    "'ld.global.L1::evict_last.u32' requires PTX 7.4 or newer", "7.3" );
			expect_lift_error( "ld.global.L1::evict_last.u32 %a, [%x];",
			    "ld.global.L1::evict_last.u32",
			    "'ld.global.L1::evict_last.u32' requires sm_70 or newer", "9.5",
			    "sm_61" );
			expect_lift_error( "st.global.L2::cache_hint.u32 [%x], %a, %y;",
			    "st.global.L2::cache_hint.u32",
			    "'st.global.L2::cache_hint.u32' requires sm_80 or newer", "9.5",
			    "sm_75" );
			expect_lift_error( "ld.global.nc.L2::256B.f64 %w, [%x];",
			    "ld.global.nc.L2::256B.f64",
			    "'ld.global.nc.L2::256B.f64' requires sm_80 or newer", "9.5", "sm_75" );
			expect_lift_error( "ld.global.L2::cache_hint.u32 %a, [%x], %b;", "%b",
			    "expected a 64-bit register" );
			expect_lift_error( "ld.global.L2::cache_hint.u32 %a, [%x], %f;", "%f",
			    "expected a 64-bit register" );
			expect_lift_error( "ldu.global.v4.f64 {%w, %w, %w, %w}, [%x];",
			    "ldu.global.v4.f64", "'ldu.global.v4.f64' does not support type .f64" );
		}

		TEST( MemoryLift, LowersHintsAndUniformLoadsToGlobalAccesses )
		{
			const auto hinted = lift_kernel(
			    "ld.global.L1::evict_normal.L2::cache_hint.u32 %a, [%x], %y;\n"
			    "st.global.L1::evict_normal.u32 [%x], %a;\nldu.global.u16 %h, [%x];" );
			const auto& load
			    = std::get<ir::vector_load>( hinted.statements[ 0 ].operation );
			EXPECT_EQ( load.space, ir::address_space::global );
			EXPECT_EQ( load.hints.level1, ir::level1_eviction::evict_normal );
			ASSERT_TRUE( load.hints.policy );
			EXPECT_TRUE( std::holds_alternative<ir::variable_read>(
			    hinted.expressions.at( load.hints.policy->index ).operation ) );
			const auto& store
			    = std::get<ir::vector_store>( hinted.statements[ 1 ].operation );
			EXPECT_EQ( store.hints.level1, ir::level1_eviction::evict_normal );
			EXPECT_EQ( store.access, ir::memory_access::weak );
			const auto& uniform = node<ir::load>( hinted,
			    std::get<ir::assign>( hinted.statements[ 2 ].operation ).value );
			EXPECT_EQ( uniform.access, ir::memory_access::weak );
			EXPECT_FALSE( uniform.hints.any() );
		}

		TEST( MemoryLift, CombinesHintOrderingWidthAndTargetRequirements )
		{
			expect_lift_error( "ld.mmio.relaxed.sys.u32 %a, [%x];",
			    "ld.mmio.relaxed.sys.u32",
			    "'ld.mmio.relaxed.sys.u32' requires PTX 8.2 or newer", "8.1" );
			expect_lift_error( "ld.mmio.acquire.sys.global.u32 %a, [%x];",
			    "ld.mmio.acquire.sys.global.u32",
			    "'ld.mmio.acquire.sys.global.u32' requires PTX 9.3 or newer", "9.2" );
			expect_lift_error( "st.mmio.release.sys.u16 [%x], %h;",
			    "st.mmio.release.sys.u16",
			    "'st.mmio.release.sys.u16' requires sm_75 or newer", "9.5", "sm_70" );
			expect_lift_error( ".reg .b128 %q; st.mmio.relaxed.sys.b128 [%x], %q;",
			    "st.mmio.relaxed.sys.b128",
			    "'st.mmio.relaxed.sys.b128' requires PTX 8.4 or newer", "8.3" );
			expect_lift_error( "ld.u32.proxy::readonly %a, [%x];",
			    "ld.u32.proxy::readonly",
			    "'ld.u32.proxy::readonly' requires PTX 9.4 or newer", "9.3", "sm_90" );
			expect_lift_error( "ld.global.u32.proxy::readonly %a, [%x];",
			    "ld.global.u32.proxy::readonly",
			    "'ld.global.u32.proxy::readonly' requires sm_90 or newer" );
			expect_lift_error(
			    ".reg .b128 %q; ld.global.b128.proxy::readonly %q, [%x];",
			    "ld.global.b128.proxy::readonly",
			    "'ld.global.b128.proxy::readonly' does not support type .b128", "9.5",
			    "sm_90" );
			expect_lift_error( "ld.relaxed.cluster.L2::cache_hint.u32 %a, [%x], %y;",
			    "ld.relaxed.cluster.L2::cache_hint.u32",
			    "'ld.relaxed.cluster.L2::cache_hint.u32' requires sm_90 or newer" );
			expect_lift_error(
			    "st.release.sys.global.L2::cache_hint.v2.u32 [%x], {%a,%b}, %c;", "%c",
			    "expected a 64-bit register" );
			expect_lift_error( "st.L2::evict_first.v4.b64 [%x], {%x,%y,%x,%y};",
			    "st.L2::evict_first.v4.b64",
			    "'st.L2::evict_first.v4.b64' requires sm_100 or newer" );
			expect_lift_error(
			    "ld.global.nc.L2::evict_last.v8.b32 {%x,%y,%x,%y,%x,%y,%x,%y}, [%x];",
			    "%x", "expected a 32-bit register", "9.5", "sm_100" );
			expect_lift_error( "ld.weak.shared.ca.u32 %a, [%b];",
			    "ld.weak.shared.ca.u32",
			    "'ld.weak.shared.ca.u32' requires PTX 6.0 or newer", "5.0", "sm_60" );
		}

		TEST( MemoryRender, KeepsHintedOperandsAndProxyQualifiers )
		{
			const auto output = emit(
			    "ld.mmio.acquire.sys.global.s8 %a, [%x];\n"
			    "st.mmio.release.sys.u8 [%x], %a;\n"
			    "ld.u32.proxy::readonly %b, [%x];\n"
			    "ld.weak.shared::cta.ca.u32 %c, [%a];\n"
			    "ld.global.cs.nc.L2::cache_hint.L2::64B.v2.u8 {%a,%b}, [%x], %y;\n"
			    "st.release.cluster.L1::evict_unchanged.L2::cache_hint.v2.b8 [%x], "
			    "{%a,%b}, %y;\n"
			    "ld.acquire.gpu.global.L1::evict_normal.L2::evict_last.L2::cache_hint."
			    "v8.u32 "
			    "{%a,%b,%c,%d,%a,%b,%c,%d}, [%x], %y;\n"
			    "st.L2::evict_first.v4.u64 [%x], {%x,%y,%x,%y};\n"
			    ".reg .b128 %q; st.global.cg.L2::cache_hint.b128 [%x], %q, %y;",
			    "sm_100" );
			expect_contains( output, "ld.mmio.acquire.sys.global.s8 %0, [%1];" );
			expect_contains( output, "st.mmio.release.sys.u8 [%0], %1;" );
			expect_contains( output, "ld.u32.proxy::readonly %0, [%1];" );
			expect_contains( output, "ld.weak.shared::cta.ca.u32 %0, [%1];" );
			expect_contains( output,
			    "ld.global.cs.nc.L2::cache_hint.L2::64B.v2.u8 {%0, %1}, [%2], %3;" );
			expect_contains( output,
			    "st.release.cluster.L1::evict_unchanged.L2::cache_hint.v2.b8 [%0], "
			    "{%1, %2}, %3;" );
			expect_contains( output,
			    "ld.acquire.gpu.global.L1::evict_normal.L2::evict_last.L2::cache_hint."
			    "v8.u32 "
			    "{%0, %1, %2, %3, %4, %5, %6, %7}, [%8], %9;" );
			expect_contains(
			    output, "st.L2::evict_first.v4.u64 [%0], {%1, %2, %3, %4};" );
			expect_contains(
			    output, "st.global.cg.L2::cache_hint.b128 [%0], b128_value, %3;" );
			expect_contains( output, "\"l\"(kd_r5) : \"memory\"" );
		}

		TEST( MemoryLift, PrefetchesWithoutPolicyAtSm75 )
		{
			const auto parsed = ptx::parse_module(
			    module_text( "ld.weak.global.L2::64B.v2.s8 {%a,%b}, [%x];\n"
			                 "ld.global.nc.L1::evict_last.L2::128B.f64 %w, [%x];",
			        "7.4", "sm_75" ) );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			const auto lifted = ptx::lift( *parsed );
			ASSERT_TRUE( lifted ) << lifted.error().message;
			const auto& statements = lifted->kernels.front().statements;
			ASSERT_EQ( statements.size(), 2u );
			const auto& pair = std::get<ir::vector_load>( statements[ 0 ].operation );
			EXPECT_EQ( pair.count, 2u );
			EXPECT_EQ( pair.hints.prefetch_size, 64u );
			EXPECT_FALSE( pair.hints.policy );
			const auto& single = std::get<ir::vector_load>( statements[ 1 ].operation );
			EXPECT_EQ( single.count, 1u );
			EXPECT_EQ( single.access, ir::memory_access::non_coherent );
			EXPECT_EQ( single.hints.level1, ir::level1_eviction::evict_last );
			EXPECT_EQ( single.hints.prefetch_size, 128u );
		}

		TEST( MemoryLift, ChecksPrefetchSizeRequirementsAndVectorPolicy )
		{
			expect_lift_error( "ld.global.L2::64B.s8 %a, [%x];", "ld.global.L2::64B.s8",
			    "'ld.global.L2::64B.s8' requires PTX 7.4 or newer", "7.3" );
			expect_lift_error( "ld.global.nc.L2::128B.v2.u32 {%a, %b}, [%x];",
			    "ld.global.nc.L2::128B.v2.u32",
			    "'ld.global.nc.L2::128B.v2.u32' requires sm_75 or newer", "9.5",
			    "sm_70" );
			expect_lift_error(
			    "ld.global.L2::cache_hint.L2::64B.v2.u32 {%a, %b}, [%x], %y;",
			    "ld.global.L2::cache_hint.L2::64B.v2.u32",
			    "'ld.global.L2::cache_hint.L2::64B.v2.u32' requires sm_80 or newer",
			    "9.5", "sm_75" );
			expect_lift_error( ".reg .b128 %q; ld.global.L2::128B.b128 %q, [%x];",
			    "ld.global.L2::128B.b128",
			    "'ld.global.L2::128B.b128' requires PTX 8.3 or newer", "8.2" );
			expect_lift_error(
			    "ld.global.L2::64B.v8.b32 {%a,%b,%c,%d,%a,%b,%c,%d}, [%x];",
			    "ld.global.L2::64B.v8.b32",
			    "'ld.global.L2::64B.v8.b32' requires PTX 8.8 or newer", "8.7",
			    "sm_100" );
			expect_lift_error( "ld.global.L2::256B.v4.b64 {%x, %y, %x, %y}, [%x];",
			    "ld.global.L2::256B.v4.b64",
			    "'ld.global.L2::256B.v4.b64' requires sm_100 or newer", "9.5",
			    "sm_90" );
			expect_lift_error(
			    "ld.global.L2::64B.v8.u16 {%a,%b,%c,%d,%a,%b,%c,%d}, [%x];",
			    "ld.global.L2::64B.v8.u16",
			    "'ld.global.L2::64B.v8.u16' does not support type .u16", "9.5",
			    "sm_100" );
			expect_lift_error(
			    "ld.global.L2::cache_hint.L2::128B.v2.u8 {%a,%b}, [%x], %c;", "%c",
			    "expected a 64-bit register" );
		}

		TEST( MemoryRender, PreservesPrefetchSizesAndVectorPolicies )
		{
			const auto output = emit(
			    ".reg .b128 %q;\n"
			    "ld.global.L2::64B.s8 %a, [%x];\n"
			    "ld.global.nc.L1::no_allocate.L2::cache_hint.L2::128B.v2.u8 "
			    "{%a, %b}, [%x], %y;\n"
			    "ld.weak.global.L1::evict_first.L2::256B.v4.b32 {%a,%b,%c,%d}, [%x];\n"
			    "ld.global.L2::cache_hint.L2::64B.b128 %q, [%x], %y;" );
			expect_contains( output, "ld.global.L2::64B.s8 %0, [%1];" );
			expect_contains( output,
			    "ld.global.nc.L1::no_allocate.L2::cache_hint."
			    "L2::128B.v2.u8 {%0, %1}, [%2], %3;" );
			expect_contains( output, "\"l\"(kd_r4), \"l\"(kd_r5) : \"memory\"" );
			expect_contains( output,
			    "ld.weak.global.L1::evict_first.L2::256B.v4.b32 {%0, %1, %2, %3}, "
			    "[%4];" );
			expect_contains( output,
			    "ld.global.L2::cache_hint.L2::64B.b128 b128_value, [%2], %3; "
			    "mov.b128" );
		}

		TEST( MemoryDecode, DistinguishesWeakParameterAccessesAndCacheOperators )
		{
			const auto parsed = ptx::parse_module(
			    module_text( "ld.weak.param::entry.cg.v2.f32 {%f, %e}, [%x+8];\n"
			                 "ld.param.ca.u8 %h, [n];\n"
			                 "st.weak.param::func.u32 [n], %a;" ) );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			const auto& instructions = parsed->entries.front().instructions;
			const auto& vector
			    = std::get<ptx::vector_load>( instructions[ 0 ].operation );
			EXPECT_EQ( vector.address.window, ptx::parameter_window::entry );
			EXPECT_EQ( vector.address.offset, 8 );
			EXPECT_EQ( vector.access, ptx::load_access::cache_global );
			EXPECT_TRUE( vector.hints.explicit_weak );
			const auto& scalar = std::get<ptx::load>( instructions[ 1 ].operation );
			EXPECT_EQ( scalar.access, ptx::load_access::cache_all );
			EXPECT_FALSE( scalar.hints.explicit_weak );
			const auto& store = std::get<ptx::store>( instructions[ 2 ].operation );
			EXPECT_EQ( store.address.window, ptx::parameter_window::function );
			EXPECT_EQ( store.access, ptx::store_access::weak );
		}

		TEST( MemoryLift, ChecksParameterWindowsAndTheirIntroduction )
		{
			expect_lift_error( "ld.param::entry.u32 %a, [n];", "ld.param::entry.u32",
			    "'ld.param::entry.u32' requires PTX 8.3 or newer", "8.2" );
			expect_lift_error( "ld.param::func.v2.u32 {%a, %b}, [%y];", "%y",
			    "expected a device function parameter address" );
			expect_parse_error( "st.param::entry.b32 [n], %a;", ".param::entry",
			    "unsupported modifier '.param::entry'" );
		}

		TEST( MemoryLift, ChecksParameterAccessRequirementsAndRanges )
		{
			expect_lift_error( "ld.param.ca.u32 %a, [%x];", "ld.param.ca.u32",
			    "'ld.param.ca.u32' requires sm_20 or newer", "2.3", "sm_13" );
			expect_lift_error( "ld.param.ca.u32 %a, [n];", "n",
			    "inline PTX kernel parameter loads require sm_70 or newer", "9.5",
			    "sm_61" );
			expect_lift_error( "ld.param.cg.v2.u32 {%a, %b}, [%x];", "%x",
			    "inline PTX kernel parameter loads require sm_70 or newer", "9.5",
			    "sm_61" );
			expect_lift_error( "isspacep.param %p, %x;", "isspacep.param",
			    "'isspacep.param' requires sm_70 or newer", "7.8", "sm_61" );
			expect_lift_error( "ld.weak.param.u32 %a, [%x];", "ld.weak.param.u32",
			    "'ld.weak.param.u32' requires PTX 6.0 or newer", "5.0", "sm_60" );
			expect_lift_error( "ld.weak.param.cg.u32 %a, [%x];", "ld.weak.param.cg.u32",
			    "'ld.weak.param.cg.u32' requires sm_70 or newer", "9.5", "sm_61" );
			expect_lift_error( "ld.param::entry.lu.u32 %a, [%x];",
			    "ld.param::entry.lu.u32",
			    "'ld.param::entry.lu.u32' requires PTX 8.3 or newer", "8.2" );
			expect_lift_error( ".reg .b128 %q; ld.param.b128 %q, [%x];",
			    "ld.param.b128", "'ld.param.b128' requires PTX 8.3 or newer", "8.2" );
			expect_lift_error( ".reg .b128 %q; ld.param.b128 %q, [%x];",
			    "ld.param.b128", "'ld.param.b128' requires sm_70 or newer", "9.5",
			    "sm_61" );
			expect_lift_error( "ld.param::func.ca.u32 %a, [%x];", "%x",
			    "expected a device function parameter address" );
			expect_lift_error( "st.param.cg.u32 [n], %a;", "n",
			    "cache operators on by-value call parameters are unsupported" );
			expect_lift_error( "ld.weak.param.cs.v2.u32 {%a, %b}, [n+4];", "n",
			    "parameter load is outside the declared parameter" );
			expect_lift_error( ".reg .b128 %q; ld.param.b128 %q, [n];", "n",
			    "parameter load is outside the declared parameter" );
		}

		TEST( MemoryRender, AddressesKernelParameterCopiesBeforeSm70 )
		{
			for ( const std::string target : { "sm_37", "sm_61", "sm_70" } )
			{
				SCOPED_TRACE( target );
				const auto text = ".version 7.8\n.target " + target
				    + "\n.address_size 64\n.visible .entry k("
				      ".param .align 8 .b8 k_param_0[192]) {\n"
				      ".reg .b64 %rd52, %rd1, %rd62; .reg .b32 %r822, %r823;\n"
				      "mov.b64 %rd52, k_param_0;\nmov.u64 %rd1, %rd52;\n"
				      "ld.param.v2.u32 {%r822, %r823}, [k_param_0];\n"
				      "ld.param.u64 %rd62, [%rd1+104];\n"
				      "ld.param.v2.u32 {%r822, %r823}, [%rd1+8];\n}";
				const auto parsed = ptx::parse_module( text );
				ASSERT_TRUE( parsed ) << parsed.error().message;
				const auto lifted = ptx::lift( *parsed );
				ASSERT_TRUE( lifted ) << lifted.error().message;
				const auto& kernel = lifted->kernels.front();
				const bool grid = target == "sm_70";
				EXPECT_EQ( kernel.parameters.front().grid_constant, grid );
				const auto space
				    = grid ? ir::address_space::param : ir::address_space::generic;
				const auto& statements = kernel.statements;
				const auto& direct
				    = std::get<ir::assign_elements>( statements.at( 2 ).operation );
				node<ir::parameter_load>( kernel, direct.values[ 0 ] );
				const auto& scalar
				    = std::get<ir::assign>( statements.at( 3 ).operation );
				EXPECT_EQ( node<ir::load>( kernel, scalar.value ).space, space );
				const auto& vector
				    = std::get<ir::assign_elements>( statements.at( 4 ).operation );
				for ( const auto lane : { 0, 1 } )
				{
					EXPECT_EQ(
					    node<ir::load>( kernel, vector.values[ lane ] ).space,
					    space );
				}
				const auto output = cuda::emit_cuda( *lifted );
				ASSERT_TRUE( output ) << output.error().message;
				EXPECT_EQ( output->contains( "__grid_constant__" ), grid );
				if ( grid )
				{
					expect_contains(
					    *output, "__cvta_generic_to_grid_constant(&kd_p0)" );
					expect_contains(
					    *output, "__cvta_grid_constant_to_generic(" );
				}
				else
				{
					expect_contains(
					    *output, "reinterpret_cast<std::uint64_t>(&kd_p0)" );
					expect_contains(
					    *output, "*reinterpret_cast<const std::uint64_t*>(" );
					EXPECT_FALSE( output->contains( "grid_constant" ) );
				}
			}
		}

		TEST( MemoryRender, AddressesTheTypedArgumentRatherThanItsConstBitCopy )
		{
			const auto parsed
			    = ptx::parse_module( ".version 7.8\n.target sm_61\n.address_size 64\n"
			                         ".visible .entry _Z1kj(.param .u32 n) {\n"
			                         ".reg .b64 %x; .reg .b32 %r;\n"
			                         "mov.b64 %x, n; ld.param.u32 %r, [%x];\n}" );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			const auto lifted = ptx::lift( *parsed );
			ASSERT_TRUE( lifted ) << lifted.error().message;
			const auto output = cuda::emit_cuda( *lifted );
			ASSERT_TRUE( output ) << output.error().message;
			expect_contains( *output, "void k(unsigned int kd_a0)" );
			expect_contains( *output, "reinterpret_cast<std::uint64_t>(&kd_a0)" );
		}

		TEST( MemoryLift, DistinguishesEntryCacheLoadsFromCallerSlotTransfers )
		{
			const auto kernel = lift_kernel(
			    "sig: .callprototype (.param .b32 _) _ (.param .b32 _);\n"
			    ".param .b32 arg, out;\n"
			    "ld.param.cg.b32 %a, [n]; st.param.cg.b32 [arg], %a;\n"
			    "call (out), %x, (arg), sig; ld.param.cg.b32 %b, [out];\n"
			    "ld.param::entry.cg.b32 %c, [n+4]; ret;" );
			EXPECT_TRUE( kernel.parameters.front().grid_constant );
			const auto& statements = kernel.statements;
			for ( const auto index : { 0u, 4u } )
			{
				const auto& load
				    = std::get<ir::vector_load>( statements.at( index ).operation );
				EXPECT_EQ( load.space, ir::address_space::param );
				EXPECT_EQ( load.access, ir::memory_access::cache_global );
				EXPECT_EQ( load.hints.entry_qualifier, index == 4 );
			}
			const auto& call
			    = std::get<ir::indirect_call>( statements.at( 2 ).operation );
			ASSERT_TRUE( call.staging );
			EXPECT_EQ( call.staging->arguments.at( 0 ).transfers.at( 0 ).access,
			    ir::memory_access::cache_global );
			ASSERT_TRUE( call.staging->result );
			EXPECT_EQ( call.staging->result->transfers.at( 0 ).access,
			    ir::memory_access::cache_global );
			EXPECT_TRUE(
			    std::holds_alternative<ir::assign>( statements.at( 3 ).operation ) );
		}

		TEST( MemoryLift, GatesCachedCallTransfersBeforeStaging )
		{
			expect_lift_error(
			    "sig: .callprototype _ (.param .b32 _); .param .b32 arg; "
			    "st.param::func.cs.b32 [arg], %a; call %x, (arg), sig;",
			    "st.param::func.cs.b32",
			    "'st.param::func.cs.b32' requires PTX 8.3 or newer", "8.2" );
			expect_lift_error(
			    "sig: .callprototype _ (.param .b32 _); .param .b32 arg; "
			    "st.weak.param.wt.u32 [arg], %a; call %x, (arg), sig;",
			    "st.weak.param.wt.u32",
			    "'st.weak.param.wt.u32' requires sm_70 or newer", "9.5", "sm_61" );
			expect_lift_error(
			    "sig: .callprototype (.param .b32 _) _ (); .param .b32 out; "
			    "call (out), %x, (), sig; ld.param::func.lu.u32 %a, [out];",
			    "ld.param::func.lu.u32",
			    "'ld.param::func.lu.u32' requires PTX 8.3 or newer", "8.2" );
		}

		TEST( MemoryLift, GatesCachedVectorAndWideTransfersBeforeStaging )
		{
			expect_lift_error(
			    "sig: .callprototype _ (.param .b32 _); .param .b32 arg; "
			    "st.weak.param.cs.v2.b16 [arg], {%a,%b}; call %x, (arg), sig;",
			    "st.weak.param.cs.v2.b16",
			    "'st.weak.param.cs.v2.b16' requires sm_70 or newer", "9.5", "sm_61" );
			expect_lift_error(
			    "sig: .callprototype (.param .b32 _) _ (); .param .b32 out; "
			    "call (out), %x, (), sig; ld.param::func.lu.v2.u16 {%a,%b}, [out];",
			    "ld.param::func.lu.v2.u16",
			    "'ld.param::func.lu.v2.u16' requires PTX 8.3 or newer", "8.2" );
			expect_lift_error( "sig: .callprototype _ (.param .align 16 .b8 _[16]); "
			                   ".reg .b128 %q; .param .align 16 .b8 arg[16]; "
			                   "st.param.wb.b128 [arg], %q; call %x, (arg), sig;",
			    "st.param.wb.b128", "'st.param.wb.b128' requires PTX 8.3 or newer",
			    "8.2" );
		}

		TEST( MemoryLift, KeepsEntryAddressAndGuardOnQualifiedParameterLoads )
		{
			const auto kernel
			    = lift_kernel( "@!%p ld.weak.param::entry.cg.v2.s16 {%a, %b}, [n+4];" );
			EXPECT_TRUE( kernel.parameters.front().grid_constant );
			const auto& statement = kernel.statements.back();
			ASSERT_TRUE( statement.guard );
			EXPECT_TRUE( statement.guard->negated );
			const auto& load = std::get<ir::vector_load>( statement.operation );
			EXPECT_EQ( load.space, ir::address_space::param );
			EXPECT_EQ( load.access, ir::memory_access::cache_global );
			EXPECT_TRUE( load.hints.entry_qualifier );
			EXPECT_TRUE( load.hints.explicit_weak );
			EXPECT_EQ( load.count, 2 );
			EXPECT_EQ( load.type, ir::memory_type::signed_integer );
			EXPECT_EQ( load.element, ir::width::b16 );
			node<ir::add>( kernel, load.address );
			const auto& extended = node<ir::sign_extend>( kernel, load.values[ 1 ] );
			EXPECT_EQ( node<ir::vector_element>( kernel, extended.value ).index, 1 );
		}

		TEST( MemoryRender, PreservesParameterWindowsCacheOperatorsAndTypedOperands )
		{
			const auto output = emit( "@!%p ld.param.ca.s8 %a, [n+7];\n"
			                          "ld.weak.param::entry.cg.v2.f32 {%f, %e}, [%x];\n"
			                          "ld.weak.param.v2.u8 {%h, %g}, [%y];\n"
			                          "ld.param::entry.cs.u16 %g, [n];\n"
			                          "ld.param.lu.b32 %b, [%x];\n"
			                          "ld.param::entry.cv.u64 %y, [%x];" );
			expect_contains( output, "__grid_constant__" );
			expect_contains( output, "__cvta_generic_to_grid_constant(" );
			expect_contains( output,
			    "if (!kd_r12) { ushort1 kd_vector; asm volatile(\"ld.param.ca.s8 "
			    "%0, [%1];\" : \"=h\"(kd_vector.x)" );
			expect_contains( output,
			    "ld.weak.param::entry.cg.v2.f32 {%0, %1}, [%2];\" : "
			    "\"=r\"(kd_vector.x), \"=r\"(kd_vector.y) : \"l\"(kd_r4)" );
			expect_contains( output,
			    "ld.weak.param.v2.u8 {%0, %1}, [%2];\" : "
			    "\"=h\"(kd_vector.x), \"=h\"(kd_vector.y) : \"l\"(kd_r5)" );
			expect_contains( output, "ld.param::entry.cs.u16 %0, [%1];" );
			expect_contains( output, "ld.param.lu.b32 %0, [%1];" );
			expect_contains( output, "ld.param::entry.cv.u64 %0, [%1];" );
		}

		TEST( MemoryRender, LoadsWideEntryParametersThroughOneScopedRegister )
		{
			const auto parsed = ptx::parse_module(
			    ".version 8.3\n.target sm_70\n.address_size 64\n"
			    ".visible .entry kernel(.param .align 16 .b8 block[16]) {\n"
			    ".reg .b128 %q; .reg .b64 %x;\n"
			    "ld.param.b128 %q, [block];\n"
			    "ld.weak.param::entry.cs.b128 %q, [%x];\n}" );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			const auto lifted = ptx::lift( *parsed );
			ASSERT_TRUE( lifted ) << lifted.error().message;
			const auto& kernel = lifted->kernels.front();
			const auto& load
			    = std::get<ir::vector_load>( kernel.statements.front().operation );
			EXPECT_FALSE( load.hints.entry_qualifier );
			EXPECT_EQ( load.count, 1 );
			EXPECT_EQ( load.type, ir::memory_type::bits );
			EXPECT_EQ( load.element, ir::width::b128 );
			EXPECT_EQ(
			    kernel.expressions.at( load.values[ 0 ].index ).type, ir::width::b128 );
			EXPECT_EQ( node<ir::vector_element>( kernel, load.values[ 0 ] ).index, 0 );
			const auto output = cuda::emit_cuda( *lifted );
			ASSERT_TRUE( output ) << output.error().message;
			expect_contains( *output, "__grid_constant__" );
			expect_contains( *output,
			    "{ .reg .b128 b128_value; ld.param.b128 b128_value, [%2]; "
			    "mov.b128 {%0, %1}, b128_value; }" );
			expect_contains( *output,
			    "ld.weak.param::entry.cs.b128 b128_value, [%2]; "
			    "mov.b128 {%0, %1}, b128_value; }\" : \"=l\"(kd_vector.x), "
			    "\"=l\"(kd_vector.y) : \"l\"(kd_r1) : \"memory\"); kd_r0 = "
			    "kd_vector;" );
		}

		TEST( MemoryRender, KeepsUnifiedOnTheAddressBeforeThePolicy )
		{
			const auto parsed = ptx::parse_module(
			    module_text( "ld.weak.global.cg.v2.u32 {%a, %b}, [%x+8].unified;\n"
			                 "ld.global.L2::cache_hint.u32 %c, [%x].unified, %y;",
			        "9.5", "sm_90" ) );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			const auto lifted = ptx::lift( *parsed );
			ASSERT_TRUE( lifted ) << lifted.error().message;
			const auto emitted = cuda::emit_cuda( *lifted );
			ASSERT_TRUE( emitted ) << emitted.error().message;
			expect_contains( *emitted, "[%2].unified;" );
			expect_contains( *emitted, "[%1].unified, %2;" );
			expect_lift_error( "ld.u32 %a, [%x].unified;", "ld.u32",
			    "'ld.u32' requires sm_90 or newer" );
			expect_lift_error( "ld.global.u32 %a, [%x].unified;", "ld.global.u32",
			    "'ld.global.u32' requires PTX 8.0 or newer", "7.8", "sm_90" );
			expect_parse_error( "ld.shared.u32 %a, [%x].unified;", ".unified",
			    "'.unified' requires a weak global or generic load" );
		}

		TEST( MemoryRender, SpellsHintedAccessesWithCudaPtx )
		{
			const auto output = emit(
			    "ld.global.L1::evict_last.u32 %a, [%x];\n"
			    "ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.u32 %b, [%x], "
			    "%y;\n"
			    "ld.global.L2::256B.f64 %w, [%x];\n"
			    "st.global.L1::evict_first.L2::cache_hint.u16 [%x], %h, %y;\n"
			    "ld.global.L1::evict_normal.u32 %c, [%x];\nldu.global.u32 %d, [%x];" );
			expect_contains( output, "\n#include <cuda/ptx>\n" );
			expect_contains( output,
			    "kd_r0 = cuda::ptx::ld_L1_evict_last(cuda::ptx::space_global, "
			    "static_cast<const "
			    "std::uint32_t*>(__cvta_global_to_generic(kd_r4)));" );
			expect_contains( output,
			    "kd_r1 = cuda::ptx::ld_nc_L1_no_allocate_L2_cache_hint_L2_256B("
			    "cuda::ptx::space_global, static_cast<const "
			    "std::uint32_t*>(__cvta_global_to_generic(kd_r4)), kd_r5);" );
			expect_contains( output,
			    "cuda::ptx::ld_L2_256B(cuda::ptx::space_global, static_cast<const "
			    "std::uint64_t*>(__cvta_global_to_generic(kd_r4)))" );
			expect_contains( output,
			    "cuda::ptx::st_L1_evict_first_L2_cache_hint(cuda::ptx::space_global, "
			    "static_cast<std::uint16_t*>(__cvta_global_to_generic(kd_r4)), "
			    "kd_r6, kd_r5);" );
			expect_contains( output, "ld.global.L1::evict_normal.u32 %0, [%1];" );
			expect_contains( output,
			    "kd_r3 = *static_cast<const "
			    "std::uint32_t*>(__cvta_global_to_generic(kd_r4));" );
		}

		TEST( MemoryLift, ScalarAccessesCarryTheirPtxTypeClass )
		{
			const auto kernel = lift_kernel( "ld.global.f32 %f, [%x];\n"
			                                 "st.global.f64 [%x], %w;\n"
			                                 "ld.global.u32 %a, [%x];\n"
			                                 "st.global.s16 [%x], %h;\n"
			                                 "ld.global.b32 %b, [%x];\n"
			                                 "ld.f32 %e, [%y];",
			    "sm_90" );
			const auto assigned = [ & ]( std::size_t index ) -> const ir::assign&
			{ return std::get<ir::assign>( kernel.statements[ index ].operation ); };
			EXPECT_EQ( node<ir::load>( kernel, assigned( 0 ).value ).element,
			    ir::memory_type::floating_point );
			EXPECT_EQ( std::get<ir::store>( kernel.statements[ 1 ].operation ).element,
			    ir::memory_type::floating_point );
			EXPECT_EQ( node<ir::load>( kernel, assigned( 2 ).value ).element,
			    ir::memory_type::unsigned_integer );
			EXPECT_EQ( std::get<ir::store>( kernel.statements[ 3 ].operation ).element,
			    ir::memory_type::signed_integer );
			EXPECT_EQ( node<ir::load>( kernel, assigned( 4 ).value ).element,
			    ir::memory_type::bits );
			const auto& generic = node<ir::load>( kernel, assigned( 5 ).value );
			EXPECT_EQ( generic.space, ir::address_space::generic );
			EXPECT_EQ( generic.element, ir::memory_type::floating_point );
			EXPECT_EQ( ir::load{}.element, ir::memory_type::bits );
			EXPECT_EQ( ir::store{}.element, ir::memory_type::bits );
		}

		TEST( MemoryRender, ReadableStoresFloatingValuesThroughTypedAliasSafeHelpers )
		{
			const auto output = emit( "mul.rn.f32 %a, 0f3F800000, 0f40000000;\n"
			                          "st.global.f32 [%x], %a;\n"
			                          "st.f32 [%y], %a;",
			    "sm_90", { .readable = true } );
			expect_contains( output, "kd_store_global<float>(" );
			expect_contains( output, "kd_store_generic<float>(" );
			expect_contains( output, "\n#include <cstring>\n" );
			expect_contains( output,
			    "template <typename T>\nstatic __device__ inline void kd_store_global("
			    "std::uint64_t address, T value)" );
			expect_contains( output,
			    "memcpy(static_cast<void*>(__cvta_global_to_generic(address)), &value, "
			    "sizeof(value));" );
			expect_contains( output,
			    "memcpy(reinterpret_cast<void*>(address), &value, sizeof(value));" );
			EXPECT_FALSE( output.contains( "kd_fp_bits(" ) ) << output;
		}

		TEST( MemoryRender, ReadableLoadsFloatingValuesThroughTypedAliasSafeHelpers )
		{
			const auto output = emit( "ld.global.f32 %f, [%x];\n"
			                          "mul.rn.f32 %a, %f, 0f3F800000;\n"
			                          "st.global.f32 [%x], %a;\n"
			                          "ld.global.f64 %w, [%x];\n"
			                          "st.global.f64 [%x], %w;",
			    "sm_80", { .readable = true } );
			expect_contains( output, "kd_load_global<float>(" );
			expect_contains( output, "kd_load_global<double>(" );
			expect_contains( output, "kd_store_global<double>(" );
			expect_contains( output,
			    "template <typename T>\nstatic __device__ inline T kd_load_global("
			    "std::uint64_t address)" );
			expect_contains( output,
			    "memcpy(&value, static_cast<const "
			    "void*>(__cvta_global_to_generic(address)), sizeof(value));" );
			EXPECT_FALSE( output.contains( "kd_fp_f32(" ) ) << output;
			EXPECT_FALSE( output.contains( "kd_fp_f64(" ) ) << output;
		}

		TEST( MemoryRender, ReadableKeepsNonOrdinaryAndIntegerFloatingAccessesAsBits )
		{
			const auto output = emit( "ld.global.cg.f32 %f, [%x];\n"
			                          "st.global.f32 [%x], %f;\n"
			                          "ld.volatile.global.f32 %e, [%x];\n"
			                          "st.global.f32 [%x], %e;\n"
			                          "ld.shared.f32 %a, [%b];\n"
			                          "st.global.f32 [%x], %a;\n"
			                          "ld.global.u32 %c, [%x];\n"
			                          "st.global.f32 [%x], %c;\n"
			                          "ld.relaxed.gpu.global.f32 %d, [%x];\n"
			                          "st.global.f32 [%x], %d;",
			    "sm_80", { .readable = true } );
			EXPECT_FALSE( output.contains( "kd_load_global" ) ) << output;
			EXPECT_FALSE( output.contains( "kd_store_global" ) ) << output;
			expect_contains( output, "kd_global<std::uint32_t>(" );
			EXPECT_FALSE( output.contains( "static_cast<float>(" ) ) << output;
		}

		TEST( MemoryRender, LeavesFlatFloatingAccessesOnTheirBitPaths )
		{
			const auto output = emit( "ld.global.f32 %f, [%x];\n"
			                          "st.global.f32 [%x], %f;" );
			EXPECT_FALSE( output.contains( "kd_load_global" ) ) << output;
			EXPECT_FALSE( output.contains( "kd_store_global" ) ) << output;
			expect_contains( output,
			    "*static_cast<const "
			    "std::uint32_t*>(__cvta_global_to_generic(kd_r4));" );
		}

		TEST( MemoryRender, ReadableGenericFloatingAccessesStayGeneric )
		{
			const auto output = emit(
			    "ld.f32 %f, [%x];\nst.f32 [%y], %f;", "sm_90", { .readable = true } );
			expect_contains( output, "kd_load_generic<float>(" );
			expect_contains( output, "kd_store_generic<float>(" );
			expect_contains( output,
			    "memcpy(&value, reinterpret_cast<const void*>(address), "
			    "sizeof(value));" );
			expect_contains( output,
			    "memcpy(reinterpret_cast<void*>(address), &value, sizeof(value));" );
			EXPECT_FALSE( output.contains( "kd_load_global" ) ) << output;
			EXPECT_FALSE( output.contains( "kd_store_global" ) ) << output;
			EXPECT_FALSE( output.contains( "__cvta_global_to_generic" ) ) << output;
		}

		TEST( MemoryRender, ReadableRecordFieldsUseObservedMemberOffsets )
		{
			const auto output = emit_parameters( ".param .u64 base, .param .u32 n",
			    "ld.param.u64 %x, [base];\nld.param.u32 %a, [n];\n"
			    "ld.global.u32 %b, [%x+360];\n"
			    "ld.global.u64 %y, [%x+440];\n"
			    "add.u32 %c, %b, %a;\n"
			    "st.global.u32 [%x+360], %c;\n"
			    "st.global.u64 [%x+440], %y;\n",
			    "sm_80", { .readable = true } );
			expect_contains( output, "struct kd_record0" );
			expect_contains( output,
			    "kd_load_global<std::uint32_t>(kd_p0 + "
			    "offsetof(kd_record0, field_360))" );
			expect_contains( output,
			    "kd_load_global<std::uint64_t>(kd_p0 + "
			    "offsetof(kd_record0, field_440))" );
			expect_contains( output,
			    "kd_store_global<std::uint32_t>(kd_p0 + "
			    "offsetof(kd_record0, field_360), " );
			expect_contains( output,
			    "kd_store_global<std::uint64_t>(kd_p0 + "
			    "offsetof(kd_record0, field_440), " );
			EXPECT_EQ( output.find( "reinterpret_cast<kd_record0" ), std::string::npos )
			    << output;
		}

		TEST( MemoryRender, ReadableGenericRecordFieldsUseGenericHelpers )
		{
			const auto output = emit_parameters( ".param .u64 base, .param .u32 n",
			    "ld.param.u64 %x, [base];\nld.param.u32 %a, [n];\n"
			    "ld.u32 %b, [%x+360];\n"
			    "ld.u64 %y, [%x+440];\n"
			    "add.u32 %c, %b, %a;\n"
			    "st.u32 [%x+360], %c;\n"
			    "st.u64 [%x+440], %y;\n",
			    "sm_80", { .readable = true } );
			expect_contains( output,
			    "kd_load_generic<std::uint32_t>(kd_p0 + "
			    "offsetof(kd_record0, field_360))" );
			expect_contains( output,
			    "kd_store_generic<std::uint64_t>(kd_p0 + "
			    "offsetof(kd_record0, field_440), " );
			EXPECT_FALSE( output.contains( "kd_load_global" ) ) << output;
			EXPECT_FALSE( output.contains( "kd_store_global" ) ) << output;
		}

		TEST( MemoryRender, ReadableRecordFloatingFieldsKeepNativeElements )
		{
			const auto output = emit_parameters( ".param .u64 base, .param .u32 n",
			    "ld.param.u64 %x, [base];\nld.param.u32 %a, [n];\n"
			    "ld.global.f32 %f, [%x+360];\n"
			    "ld.global.u64 %y, [%x+440];\n"
			    "mul.rn.f32 %e, %f, 0f40000000;\n"
			    "st.global.f32 [%x+360], %e;\n"
			    "st.global.u64 [%x+440], %y;\n",
			    "sm_90", { .readable = true } );
			expect_contains( output,
			    "kd_load_global<float>(kd_p0 + offsetof(kd_record0, "
			    "field_360))" );
			expect_contains( output,
			    "kd_store_global<float>(kd_p0 + offsetof(kd_record0, "
			    "field_360), " );
			EXPECT_FALSE( output.contains( "kd_fp_f32(" ) ) << output;
		}

		TEST( MemoryRender, ReadableRecordConflictsStayOnPlainAddresses )
		{
			const auto output = emit_parameters( ".param .u64 base, .param .u32 n",
			    "ld.param.u64 %x, [base];\nld.param.u32 %a, [n];\n"
			    "ld.global.u32 %b, [%x+360];\n"
			    "ld.global.u64 %y, [%x+360];\n"
			    "add.u32 %c, %b, %a;\n"
			    "st.global.u32 [%x+360], %c;\n"
			    "st.global.u64 [%x+440], %y;\n",
			    "sm_80", { .readable = true } );
			EXPECT_FALSE( output.contains( "offsetof(" ) ) << output;
			EXPECT_FALSE( output.contains( "kd_load_global" ) ) << output;
			EXPECT_FALSE( output.contains( "kd_store_global" ) ) << output;
		}

		TEST( MemoryRender, FlatRecordAccessesStayOnTheirBitPaths )
		{
			const auto output = emit_parameters( ".param .u64 base, .param .u32 n",
			    "ld.param.u64 %x, [base];\nld.param.u32 %a, [n];\n"
			    "ld.global.u32 %b, [%x+360];\n"
			    "ld.global.u64 %y, [%x+440];\n"
			    "add.u32 %c, %b, %a;\n"
			    "st.global.u32 [%x+360], %c;\n"
			    "st.global.u64 [%x+440], %y;\n",
			    "sm_80", {} );
			EXPECT_FALSE( output.contains( "offsetof(" ) ) << output;
			EXPECT_FALSE( output.contains( "kd_load_global" ) ) << output;
			EXPECT_FALSE( output.contains( "kd_store_global" ) ) << output;
		}

		TEST( MemoryRender, ReadableIndexedGlobalAccessesUseArrayAggregates )
		{
			const auto output = emit_parameters( ".param .u64 base, .param .u32 n",
			    "ld.param.u64 %x, [base];\nld.param.u32 %a, [n];\n"
			    ".reg .b64 %z;\nmul.wide.u32 %y, %a, 4;\n"
			    "add.s64 %z, %x, %y;\n"
			    "ld.global.u32 %b, [%z];\n"
			    "add.u32 %c, %b, %a;\n"
			    "st.global.u32 [%x], %c;\n",
			    "sm_80", { .readable = true } );
			expect_contains( output, "kd_global_array<std::uint32_t>{kd_p0}[kd_p1]" );
			expect_contains( output, "struct kd_global_array" );
			expect_contains( output, "base + index * sizeof(T)" );
			expect_contains( output, "__cvta_global_to_generic(address)" );
		}

		TEST( MemoryRender, ReadableIndexedGlobalStoresUseArrayAggregates )
		{
			const auto output = emit_parameters( ".param .u64 base, .param .u32 n",
			    "ld.param.u64 %x, [base];\nld.param.u32 %a, [n];\n"
			    ".reg .b64 %z;\nmul.wide.u32 %y, %a, 4;\n"
			    "add.s64 %z, %x, %y;\n"
			    "st.global.u32 [%z], %a;\n",
			    "sm_80", { .readable = true } );
			expect_contains(
			    output, "kd_global_array<std::uint32_t>{kd_p0}.store(kd_p1, kd_p1)" );
		}

		TEST( MemoryRender, ReadableIndexedGenericAccessesUseGenericAggregates )
		{
			const auto output = emit_parameters( ".param .u64 base, .param .u32 n",
			    "ld.param.u64 %x, [base];\nld.param.u32 %a, [n];\n"
			    ".reg .b64 %z;\nmul.wide.u32 %y, %a, 4;\n"
			    "add.s64 %z, %x, %y;\n"
			    "ld.u32 %b, [%z];\n"
			    "add.u32 %c, %b, %a;\n"
			    "st.u32 [%x], %c;\n",
			    "sm_80", { .readable = true } );
			expect_contains( output, "kd_generic_array<std::uint32_t>{kd_p0}[kd_p1]" );
			expect_contains( output,
			    "memcpy(&value, reinterpret_cast<const void*>(address), "
			    "sizeof(value));" );
			EXPECT_FALSE( output.contains( "kd_global_array" ) ) << output;
		}

		TEST( MemoryRender, ReadableIndexedFloatingLoadsKeepNativeElements )
		{
			const auto output = emit_parameters( ".param .u64 base, .param .u32 n",
			    "ld.param.u64 %x, [base];\nld.param.u32 %a, [n];\n"
			    ".reg .b64 %z;\nmul.wide.u32 %y, %a, 4;\n"
			    "add.s64 %z, %x, %y;\n"
			    "ld.global.f32 %f, [%z];\n"
			    "mul.rn.f32 %e, %f, 0f40000000;\n"
			    "st.global.f32 [%x], %e;\n",
			    "sm_90", { .readable = true } );
			expect_contains( output, "kd_global_array<float>{kd_p0}[kd_p1]" );
			expect_contains( output, "kd_store_global<float>(" );
			EXPECT_FALSE( output.contains( "kd_fp_f32(" ) ) << output;
		}

		TEST( MemoryRender, ReadableIndexedAccessesNeedTheExactElementScale )
		{
			const auto output = emit_parameters( ".param .u64 base, .param .u32 n",
			    "ld.param.u64 %x, [base];\nld.param.u32 %a, [n];\n"
			    ".reg .b64 %z;\nmul.wide.u32 %y, %a, 3;\n"
			    "add.s64 %z, %x, %y;\n"
			    "ld.global.u32 %b, [%z];\n"
			    "add.u32 %c, %b, %a;\n"
			    "st.global.u32 [%x], %c;\n",
			    "sm_80", { .readable = true } );
			EXPECT_FALSE( output.contains( "global_array" ) ) << output;
			EXPECT_FALSE( output.contains( "generic_array" ) ) << output;
		}

		TEST( MemoryRender, ReadableIndexedAccessesKeepHintsOnTheirPaths )
		{
			const auto output = emit_parameters( ".param .u64 base, .param .u32 n",
			    "ld.param.u64 %x, [base];\nld.param.u32 %a, [n];\n"
			    ".reg .b64 %z;\nmul.wide.u32 %y, %a, 4;\n"
			    "add.s64 %z, %x, %y;\n"
			    "ld.global.cg.u32 %b, [%z];\n"
			    "add.u32 %c, %b, %a;\n"
			    "st.global.u32 [%x], %c;\n",
			    "sm_80", { .readable = true } );
			expect_contains( output, "__ldcg(" );
			EXPECT_FALSE( output.contains( "global_array" ) ) << output;
		}

		TEST( MemoryRender, ReadableIndexedAccessesKeepExplicitWeakOnTheirPaths )
		{
			const auto output = emit_parameters( ".param .u64 base, .param .u32 n",
			    "ld.param.u64 %x, [base];\nld.param.u32 %a, [n];\n"
			    ".reg .b64 %z;\nmul.wide.u32 %y, %a, 4;\n"
			    "add.s64 %z, %x, %y;\n"
			    "ld.weak.global.u32 %b, [%z];\n"
			    "add.u32 %c, %b, %a;\n"
			    "st.global.u32 [%x], %c;\n",
			    "sm_80", { .readable = true } );
			EXPECT_FALSE( output.contains( "global_array" ) ) << output;
			expect_contains( output,
			    "*static_cast<const std::uint32_t*>(__cvta_global_to_generic(" );
		}
	}
}
