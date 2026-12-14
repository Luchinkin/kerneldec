#include <kerneldec/cuda/emit.hh>
#include <kerneldec/ptx/lift.hh>
#include <kerneldec/ptx/module.hh>

#include <gtest/gtest.h>

#include <cstddef>
#include <expected>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>

namespace kerneldec::ptx
{
	namespace
	{
		// Variable indices: %p 0, %rd 1, %r 2, %s 3, %x 4, %y 5, %h 6, %g 7.
		constexpr std::string_view registers
		    = ".reg .pred %p; .reg .b64 %rd; .reg .b32 %r, "
		      "%s; .reg .b64 %x, %y; .reg .b16 %h, %g;\n";

		std::string module_text( std::string_view body, std::string_view version = "9.5",
		    std::string_view target = "sm_80" )
		{
			return ".version " + std::string( version ) + "\n.target "
			    + std::string( target )
			    + "\n.address_size 64\n.visible .entry kernel(.param .u64 ptr) {\n"
			    + std::string( registers ) + std::string( body ) + "\n}";
		}

		std::size_t offset_of(
		    const std::string& text, std::string_view body, std::string_view offending )
		{
			return text.find( body ) + body.rfind( offending );
		}

		void expect_parse_error(
		    std::string_view body, std::string_view offending, std::string_view message )
		{
			SCOPED_TRACE( body );
			const auto text = module_text( body );
			const auto parsed = parse_module( text );
			ASSERT_FALSE( parsed );
			EXPECT_EQ( parsed.error().message, message );
			EXPECT_EQ( parsed.error().span.offset, offset_of( text, body, offending ) );
			EXPECT_EQ( parsed.error().span.length, offending.size() );
		}

		void expect_lift_error( std::string_view body, std::string_view offending,
		    std::string_view message, std::string_view version = "9.5",
		    std::string_view target = "sm_80" )
		{
			SCOPED_TRACE( body );
			const auto text = module_text( body, version, target );
			const auto parsed = parse_module( text );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			const auto lifted = lift( *parsed );
			ASSERT_FALSE( lifted );
			EXPECT_EQ( lifted.error().message, message );
			EXPECT_EQ( lifted.error().span.offset, offset_of( text, body, offending ) );
			EXPECT_EQ( lifted.error().span.length, offending.size() );
		}

		std::expected<ir::module, diagnostic> lift_body( std::string_view body,
		    std::string_view version = "9.5", std::string_view target = "sm_80" )
		{
			const auto parsed = parse_module( module_text( body, version, target ) );
			if ( !parsed )
			{
				return std::unexpected( parsed.error() );
			}
			return lift( *parsed );
		}

		std::string emit_body( std::string_view body )
		{
			const auto lifted = lift_body( body );
			if ( !lifted )
			{
				ADD_FAILURE() << lifted.error().message << "\n" << body;
				return {};
			}
			const auto output = cuda::emit_cuda( *lifted );
			if ( !output )
			{
				ADD_FAILURE() << output.error().message << "\n" << body;
				return {};
			}
			return *output;
		}

		void expect_contains( std::string_view output, std::string_view expected )
		{
			EXPECT_NE( output.find( expected ), std::string_view::npos )
			    << expected << "\nin:\n"
			    << output;
		}

		TEST( Atomic, DecodesFormsQualifiersInAnyOrderAndOperandSpans )
		{
			const std::string_view body
			    = "atom.add.gpu.global.relaxed.u32 %r, [%rd+8], %s;\n"
			      "atom.global.cas.b64 %x, [%rd], %y, 7;\n"
			      "atom.global.exch.b32 _, [%rd], %s;\n"
			      "red.global.min.s64 [%rd], %y;";
			const auto text = module_text( body );
			const auto parsed = parse_module( text );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			const auto& instructions = parsed->entries.front().instructions;
			ASSERT_EQ( instructions.size(), 4u );

			const auto& update = std::get<atomic>( instructions[ 0 ].operation );
			EXPECT_EQ( update.operation, atomic_operation::add );
			EXPECT_EQ( update.form, atomic_form::returning );
			EXPECT_EQ( update.semantics, atomic_semantics::relaxed );
			EXPECT_EQ( update.scope, atomic_scope::gpu );
			EXPECT_EQ( text.substr(
			               update.semantics_span.offset, update.semantics_span.length ),
			    ".relaxed" );
			EXPECT_EQ(
			    text.substr( update.scope_span.offset, update.scope_span.length ),
			    ".gpu" );
			EXPECT_FALSE( update.no_flush );
			EXPECT_EQ(
			    update.type, ( scalar_type{ type_class::unsigned_integer, 32 } ) );
			ASSERT_TRUE( update.destination );
			EXPECT_EQ( text.substr( update.destination->span.offset,
			               update.destination->span.length ),
			    "%r" );
			EXPECT_EQ( update.address.offset, 8 );
			EXPECT_EQ(
			    text.substr( update.value.span.offset, update.value.span.length ),
			    "%s" );
			EXPECT_FALSE( update.replacement );

			const auto& swap = std::get<atomic>( instructions[ 1 ].operation );
			EXPECT_EQ( swap.operation, atomic_operation::compare_exchange );
			EXPECT_EQ( swap.semantics, atomic_semantics::unspecified );
			EXPECT_EQ( swap.scope, atomic_scope::unspecified );
			ASSERT_TRUE( swap.replacement );
			EXPECT_EQ( text.substr( swap.replacement->span.offset,
			               swap.replacement->span.length ),
			    "7" );

			const auto& discarded = std::get<atomic>( instructions[ 2 ].operation );
			EXPECT_EQ( discarded.operation, atomic_operation::exchange );
			EXPECT_EQ( discarded.form, atomic_form::discarding );
			EXPECT_FALSE( discarded.destination );

			const auto& reduction = std::get<atomic>( instructions[ 3 ].operation );
			EXPECT_EQ( reduction.operation, atomic_operation::minimum );
			EXPECT_EQ( reduction.form, atomic_form::reduction );
			EXPECT_FALSE( reduction.destination );
			EXPECT_EQ(
			    reduction.type, ( scalar_type{ type_class::signed_integer, 64 } ) );
		}

		TEST( Atomic, LocatesUnsupportedSpacesSemanticsScopesAndMissingModifiers )
		{
			struct example
			{
				std::string_view body;
				std::string_view offending;
				std::string_view message;
			};
			constexpr example examples[]{
			    { "atom.local.add.u32 %r, [%rd], %s;", ".local",
			        "unsupported modifier '.local'" },
			    { "red.const.add.u32 [%rd], %s;", ".const",
			        "unsupported modifier '.const'" },
			    { "atom.shared.global.add.u32 %r, [%r], %s;", ".global",
			        "unsupported modifier '.global'" },
			    { "red.global.acquire.add.u32 [%rd], %s;", ".acquire",
			        "unsupported modifier '.acquire'" },
			    { "red.acq_rel.global.add.u32 [%rd], %s;", ".acq_rel",
			        "unsupported modifier '.acq_rel'" },
			    { "atom.global.relaxed.acquire.add.u32 %r, [%rd], %s;", ".acquire",
			        "unsupported modifier '.acquire'" },
			    { "atom.global.cta.gpu.add.u32 %r, [%rd], %s;", ".gpu",
			        "unsupported modifier '.gpu'" },
			    { "atom.global.min.noftz.u32 %r, [%rd], %s;", ".noftz",
			        "unsupported modifier '.noftz'" },
			    { "red.global.add.noftz.noftz.f16 [%rd], %h;", ".noftz",
			        "unsupported modifier '.noftz'" },
			    { "atom.shared.add.L2::cache_hint.u32 %r, [%r], %s, %x;",
			        ".L2::cache_hint", "unsupported modifier '.L2::cache_hint'" },
			    { "atom.global.cas.L2::cache_hint.b32 %r, [%rd], %s, %s, %x;",
			        ".L2::cache_hint", "unsupported modifier '.L2::cache_hint'" },
			    { "atom.shared.v2.f32.add {%r, %s}, [%r], {%r, %s};", ".v2",
			        "unsupported modifier '.v2'" },
			    { "atom.global.v4.and.b32 {%r, %s, %r, %s}, [%rd], {%r, %s, %r, %s};",
			        ".v4", "unsupported modifier '.v4'" },
			    { "atom.global.v2.v4.f32.add {%r, %s}, [%rd], {%r, %s};", ".v4",
			        "unsupported modifier '.v4'" },
			    { "red.global.v2.f16.min [%rd], {%h, %g};", "red.global.v2.f16.min",
			        "expected '.noftz' in 'red.global.v2.f16.min'" },
			    { "atom.global.max.noftz.f16 %h, [%rd], %g;", ".noftz",
			        "unsupported modifier '.noftz'" },
			    { "atom.global.exch.b256 %x, [%rd], %y;", ".b256",
			        "unknown type '.b256'" },
			    { "atom.global.global.add.u32 %r, [%rd], %s;", ".global",
			        "unsupported modifier '.global'" },
			    { "atom.global.relaxed.relaxed.add.u32 %r, [%rd], %s;", ".relaxed",
			        "unsupported modifier '.relaxed'" },
			    { "atom.global.add.min.u32 %r, [%rd], %s;", ".min",
			        "unsupported modifier '.min'" },
			    { "atom.global.add.u32.u32 %r, [%rd], %s;", ".u32",
			        "unsupported modifier '.u32'" },
			    { "atom.global.u32 %r, [%rd], %s;", "atom.global.u32",
			        "expected atomic operation in 'atom.global.u32'" },
			    { "atom.global.add %r, [%rd], %s;", "atom.global.add",
			        "expected type in 'atom.global.add'" },
			};
			for ( const auto& item : examples )
			{
				expect_parse_error( item.body, item.offending, item.message );
			}
		}

		TEST( Atomic, RejectsTypesOutsideTables41And42 )
		{
			constexpr std::string_view cases[]{ "atom.global.add.s64 %x, [%rd], %y;",
			    "atom.global.add.b32 %r, [%rd], %s;",
			    "atom.global.add.f16 %r, [%rd], %s;",
			    "atom.global.and.u32 %r, [%rd], %s;",
			    "atom.global.or.s64 %x, [%rd], %y;",
			    "atom.global.exch.u32 %r, [%rd], %s;",
			    "atom.global.add.noftz.f64 %x, [%rd], %y;",
			    "atom.global.add.noftz.u32 %r, [%rd], %s;",
			    "atom.global.add.bf16 %h, [%rd], %g;",
			    "red.global.add.f16x2 [%rd], %s;",
			    "red.global.add.noftz.f64 [%rd], %y;",
			    "atom.global.exch.b16 %h, [%rd], %g;",
			    "atom.global.inc.s32 %r, [%rd], %s;",
			    "atom.global.dec.u64 %x, [%rd], %y;",
			    "atom.global.min.b32 %r, [%rd], %s;",
			    "atom.global.max.f32 %r, [%rd], %s;", "red.global.exch.b32 [%rd], %s;",
			    "red.global.cas.b32 [%rd], %s, %s;", "red.global.add.s64 [%rd], %y;" };
			for ( const auto body : cases )
			{
				const auto opcode = body.substr( 0, body.find( ' ' ) );
				const auto type = opcode.substr( opcode.rfind( '.' ) );
				expect_lift_error( body, opcode,
				    "'" + std::string( opcode ) + "' does not support type "
				        + std::string( type ) );
			}
		}

		TEST( Atomic, AppliesVersionAndTargetNotesIncludingExplicitDefaults )
		{
			expect_lift_error( "atom.global.add.f64 %x, [%rd], %y;",
			    "atom.global.add.f64", "'atom.global.add.f64' requires sm_60 or newer",
			    "5.0", "sm_52" );
			expect_lift_error( "red.global.add.f64 [%rd], %y;", "red.global.add.f64",
			    "'red.global.add.f64' requires PTX 5.0 or newer", "4.3", "sm_52" );
			expect_lift_error( "atom.global.and.b64 %x, [%rd], %y;",
			    "atom.global.and.b64", "'atom.global.and.b64' requires sm_32 or newer",
			    "5.0", "sm_30" );
			expect_lift_error( "red.global.max.s64 [%rd], %y;", "red.global.max.s64",
			    "'red.global.max.s64' requires sm_32 or newer", "5.0", "sm_30" );
			expect_lift_error( "atom.gpu.global.add.u32 %r, [%rd], %s;",
			    "atom.gpu.global.add.u32",
			    "'atom.gpu.global.add.u32' requires sm_60 or newer", "5.0", "sm_52" );
			expect_lift_error( "red.relaxed.global.add.u32 [%rd], %s;",
			    "red.relaxed.global.add.u32",
			    "'red.relaxed.global.add.u32' requires PTX 6.0 or newer", "5.0",
			    "sm_60" );
			expect_lift_error( "atom.global.relaxed.add.u32 %r, [%rd], %s;",
			    "atom.global.relaxed.add.u32",
			    "'atom.relaxed.global.add.u32' requires sm_70 or newer", "6.0",
			    "sm_62" );
			for ( const auto body : { "atom.global.add.f64 %x, [%rd], %y;",
			          "atom.gpu.global.min.s64 %x, [%rd], %y;",
			          "red.global.and.b64 [%rd], %y;",
			          "atom.global.cas.b64 %x, [%rd], %y, 1;" } )
			{
				const auto lifted = lift_body( body, "5.0", "sm_60" );
				EXPECT_TRUE( lifted ) << body << ": " << lifted.error().message;
			}
			const auto relaxed = lift_body(
			    "atom.relaxed.gpu.global.exch.b32 %r, [%rd], %s;", "6.0", "sm_70" );
			EXPECT_TRUE( relaxed ) << relaxed.error().message;
			expect_lift_error( "atom.global.add.noftz.f32 %r, [%rd], %s;",
			    "atom.global.add.noftz.f32",
			    "'atom.global.add.noftz.f32' requires PTX 9.4 or newer", "9.3",
			    "sm_90" );
			expect_lift_error( "red.add.noftz.f32 [%rd], %s;", "red.add.noftz.f32",
			    "'red.add.noftz.f32' requires sm_90 or newer", "9.4", "sm_89" );
			expect_lift_error( "atom.global.add.L2::cache_hint.u32 %r, [%rd], %s, %x;",
			    "atom.global.add.L2::cache_hint.u32",
			    "'atom.global.add.L2::cache_hint.u32' requires PTX 7.4 or newer", "7.3",
			    "sm_80" );
			expect_lift_error( "red.global.and.L2::cache_hint.b32 [%rd], %s, %x;",
			    "red.global.and.L2::cache_hint.b32",
			    "'red.global.and.L2::cache_hint.b32' requires sm_80 or newer", "9.5",
			    "sm_75" );
			expect_lift_error( "atom.global.v2.f32.add {%r, %s}, [%rd], {%r, %s};",
			    "atom.global.v2.f32.add",
			    "'atom.global.add.v2.f32' requires PTX 8.1 or newer", "8.0", "sm_90" );
			expect_lift_error(
			    "red.global.add.noftz.v8.bf16 [%rd], {%h, %g, %h, %g, %h, "
			    "%g, %h, %g};",
			    "red.global.add.noftz.v8.bf16",
			    "'red.global.add.noftz.v8.bf16' requires sm_90 or newer" );
			expect_lift_error(
			    "atom.global.add.v8.f32 {%r, %s, %r, %s, %r, %s, %r, %s}, "
			    "[%rd], {%r, %s, %r, %s, %r, %s, %r, %s};",
			    "atom.global.add.v8.f32",
			    "'atom.global.add.v8.f32' does not support type .f32", "9.5", "sm_90" );
			expect_lift_error(
			    "atom.global.max.noftz.v8.f16x2 {%r, %s, %r, %s, %r, %s, "
			    "%r, %s}, [%rd], {%r, %s, %r, %s, %r, %s, %r, %s};",
			    "atom.global.max.noftz.v8.f16x2",
			    "'atom.global.max.noftz.v8.f16x2' does not support type .f16x2", "9.5",
			    "sm_90" );
			expect_lift_error( "atom.global.add.v2.f16 {%h, %g}, [%rd], {%h, %g};",
			    "atom.global.add.v2.f16",
			    "'atom.global.add.v2.f16' does not support type .f16", "9.5", "sm_90" );
			expect_lift_error( "atom.global.add.L2::cache_hint.u32 %r, [%rd], %s, %r;",
			    "%r", "expected a 64-bit register" );
			for ( const auto body : { "atom.global.add.noftz.f32 %r, [%rd], %s;",
			          "atom.shared.add.noftz.f32 %r, [%r], %s;",
			          "atom.add.L2::cache_hint.u64 %x, [%rd], 1, %y;",
			          ".reg .b128 %q; atom.global.exch.L2::cache_hint.b128 _, [%rd], "
			          "%q, %x;",
			          "atom.acquire.sys.global.max.noftz.v8.bf16 {%h, _, %h, %g, %h, "
			          "%g, %h, "
			          "%g}, [%rd], {%h, %g, %h, %g, %h, %g, %h, %g};",
			          "red.release.cluster.add.noftz.L2::cache_hint.v4.f32 [%rd], {%r, "
			          "%s, "
			          "%r, %s}, %y;",
			          "atom.global.add.v2.f32 _, [%rd], {%r, %s};" } )
			{
				const auto lifted = lift_body( body, "9.5", "sm_90" );
				EXPECT_TRUE( lifted ) << body << ": " << lifted.error().message;
			}
		}

		TEST( Atomic, ZeroExtendsWideStoresExchangesAndComparands )
		{
			const auto module
			    = lift_body( ".reg .b128 %wide;\n"
			                 "st.global.b128 [%rd], -1;\n"
			                 "atom.global.exch.b128 %wide, [%rd], -1;\n"
			                 "atom.global.cas.b128 %wide, [%rd], -1, %wide;\n"
			                 "atom.shared::cluster.cas.b128 _, [%r], -1, %wide;",
			        "9.5", "sm_90" );
			ASSERT_TRUE( module ) << module.error().message;
			const auto& kernel = module->kernels.front();
			const auto& body = kernel.statements;
			const auto& peer = std::get<ir::cluster_atomic>( body.at( 3 ).operation );
			ASSERT_TRUE( peer.compare );
			for ( const auto value :
			    { std::get<ir::vector_store>( body.at( 0 ).operation ).values[ 0 ],
			        std::get<ir::atomic_update>( body.at( 1 ).operation ).value,
			        std::get<ir::atomic_compare_exchange>( body.at( 2 ).operation )
			            .expected,
			        *peer.compare } )
			{
				const auto& pair = std::get<ir::wide_pack>(
				    kernel.expressions.at( value.index ).operation );
				const auto word = [ & ]( unsigned lane )
				{
					return std::get<ir::constant>(
					    kernel.expressions.at( pair.halves[ lane ].index )
					        .operation )
					    .value;
				};
				EXPECT_EQ( word( 0 ), ~std::uint64_t{} );
				EXPECT_EQ( word( 1 ), 0u );
			}
			expect_lift_error(
			    ".reg .b128 %wide; atom.global.cas.b128 _, [%rd], %wide, 1;", "1",
			    "expected a .b128 register", "9.5", "sm_90" );
		}

		TEST( Atomic, AppliesSharedAndGenericSpaceNotes )
		{
			expect_lift_error( "atom.shared.exch.b64 %x, [%r], %y;",
			    "atom.shared.exch.b64",
			    "'atom.shared.exch.b64' requires sm_20 or newer", "2.3", "sm_13" );
			expect_lift_error( "red.shared.add.u64 [%r], %y;", "red.shared.add.u64",
			    "'red.shared.add.u64' requires sm_20 or newer", "2.3", "sm_13" );
			expect_lift_error( "atom.add.u32 %r, [%rd], %s;", "atom.add.u32",
			    "'atom.add.u32' requires sm_20 or newer", "2.3", "sm_13" );
			expect_lift_error( "red.shared::cta.add.u32 [%r], %s;",
			    "red.shared::cta.add.u32",
			    "'red.shared::cta.add.u32' requires PTX 7.8 or newer", "7.7" );
			expect_lift_error( "atom.shared.add.u32 %r, [%y], %p;", "%p",
			    "expected a 32-bit integer or bit-size register" );
			for ( const auto body : { "atom.shared.add.u32 %r, [%r], %s;",
			          "atom.shared.cas.b32 %r, [%r], %s, 1;",
			          "red.shared.add.u32 [%rd], %s;" } )
			{
				const auto lifted = lift_body( body, "2.3", "sm_13" );
				EXPECT_TRUE( lifted ) << body << ": " << lifted.error().message;
			}
			for ( const auto body : { "atom.add.u32 %r, [%rd], %s;",
			          "atom.shared::cta.exch.b64 _, [%r], %y;",
			          "red.relaxed.gpu.shared.max.s64 [%rd+8], %y;",
			          "atom.shared.add.f64 %x, [%rd], %y;" } )
			{
				const auto lifted = lift_body( body );
				EXPECT_TRUE( lifted ) << body << ": " << lifted.error().message;
			}
		}

		TEST( Atomic, LowersEveryOperationToItsIrNodeWithOptionalDestination )
		{
			struct lowering
			{
				std::string_view body;
				ir::atomic_operation operation;
				std::optional<ir::variable_id> destination;
			};
			const lowering cases[]{
			    { "atom.global.and.b32 %r, [%rd], %s;",
			        ir::atomic_operation::bitwise_and, ir::variable_id{ 2 } },
			    { "atom.global.or.b64 %x, [%rd], %y;", ir::atomic_operation::bitwise_or,
			        ir::variable_id{ 4 } },
			    { "red.global.xor.b32 [%rd], %s;", ir::atomic_operation::bitwise_xor,
			        std::nullopt },
			    { "atom.global.exch.b64 _, [%rd], %y;", ir::atomic_operation::exchange,
			        std::nullopt },
			    { "atom.global.add.s32 %r, [%rd], %s;", ir::atomic_operation::add,
			        ir::variable_id{ 2 } },
			    { "red.global.add.u64 [%rd], %y;", ir::atomic_operation::add,
			        std::nullopt },
			    { "atom.global.add.f32 %r, [%rd], %s;",
			        ir::atomic_operation::floating_add, ir::variable_id{ 2 } },
			    { "red.global.add.f64 [%rd], %y;", ir::atomic_operation::floating_add,
			        std::nullopt },
			    { "atom.global.inc.u32 %r, [%rd], %s;", ir::atomic_operation::increment,
			        ir::variable_id{ 2 } },
			    { "red.global.dec.u32 [%rd], %s;", ir::atomic_operation::decrement,
			        std::nullopt },
			    { "atom.global.min.u32 %r, [%rd], %s;",
			        ir::atomic_operation::unsigned_minimum, ir::variable_id{ 2 } },
			    { "atom.global.max.u64 %x, [%rd], %y;",
			        ir::atomic_operation::unsigned_maximum, ir::variable_id{ 4 } },
			    { "atom.global.min.s64 %x, [%rd], %y;",
			        ir::atomic_operation::signed_minimum, ir::variable_id{ 4 } },
			    { "red.global.max.s32 [%rd], %s;", ir::atomic_operation::signed_maximum,
			        std::nullopt },
			};
			for ( const auto& item : cases )
			{
				SCOPED_TRACE( item.body );
				const auto lifted = lift_body( item.body );
				ASSERT_TRUE( lifted ) << lifted.error().message;
				const auto& kernel = lifted->kernels.front();
				const auto& update = std::get<ir::atomic_update>(
				    kernel.statements.front().operation );
				EXPECT_EQ( update.operation, item.operation );
				EXPECT_EQ(
				    update.destination.has_value(), item.destination.has_value() );
				if ( item.destination )
				{
					EXPECT_EQ(
					    update.destination->index, item.destination->index );
				}
				EXPECT_EQ( update.space, ir::address_space::global );
				EXPECT_EQ(
				    std::get<ir::variable_read>(
				        kernel.expressions[ update.address.index ].operation )
				        .variable.index,
				    1u );
				const auto& value = kernel.expressions[ update.value.index ];
				EXPECT_EQ( value.type,
				    item.body.contains( "%y" ) ? ir::width::b64 : ir::width::b32 );
			}

			const auto lifted
			    = lift_body( "@!%p atom.global.cas.b32 %r, [%rd+8], %s, 7;" );
			ASSERT_TRUE( lifted ) << lifted.error().message;
			const auto& kernel = lifted->kernels.front();
			const auto& statement = kernel.statements.front();
			ASSERT_TRUE( statement.guard );
			EXPECT_TRUE( statement.guard->negated );
			const auto& swap
			    = std::get<ir::atomic_compare_exchange>( statement.operation );
			ASSERT_TRUE( swap.destination );
			EXPECT_EQ( swap.destination->index, 2u );
			EXPECT_TRUE( std::holds_alternative<ir::add>(
			    kernel.expressions[ swap.address.index ].operation ) );
			EXPECT_TRUE( std::holds_alternative<ir::variable_read>(
			    kernel.expressions[ swap.expected.index ].operation ) );
			const auto& desired = kernel.expressions[ swap.desired.index ];
			EXPECT_EQ( desired.type, ir::width::b32 );
			EXPECT_EQ( std::get<ir::constant>( desired.operation ).value, 7u );
		}

		TEST( Atomic, RendersCudaAtomicsWithExactPointerAndValueTypes )
		{
			struct rendering
			{
				std::string_view body;
				std::string_view statement;
			};
			constexpr rendering cases[]{
			    { "atom.global.add.u32 %r, [%rd], %s;",
			        "    kd_r2 = atomicAdd(static_cast<unsigned "
			        "int*>(__cvta_global_to_generic(kd_r1)), kd_r3);\n" },
			    { "atom.global.add.u64 %x, [%rd], %y;",
			        "    kd_r4 = atomicAdd(static_cast<unsigned long "
			        "long*>(__cvta_global_to_generic(kd_r1)), static_cast<unsigned "
			        "long "
			        "long>(kd_r5));\n" },
			    { "atom.add.global.gpu.relaxed.s32 %r, [%rd], %s;",
			        "    kd_r2 = atomicAdd(static_cast<unsigned "
			        "int*>(__cvta_global_to_generic(kd_r1)), kd_r3);\n" },
			    { "red.global.and.b32 [%rd], %s;",
			        "    atomicAnd(static_cast<unsigned "
			        "int*>(__cvta_global_to_generic(kd_r1)), "
			        "kd_r3);\n" },
			    { "atom.global.or.b64 _, [%rd], %y;",
			        "    atomicOr(static_cast<unsigned long "
			        "long*>(__cvta_global_to_generic(kd_r1)), static_cast<unsigned "
			        "long "
			        "long>(kd_r5));\n" },
			    { "atom.global.xor.b32 %r, [%rd], %s;",
			        "    kd_r2 = atomicXor(static_cast<unsigned "
			        "int*>(__cvta_global_to_generic(kd_r1)), kd_r3);\n" },
			    { "atom.global.exch.b64 %x, [%rd], %y;",
			        "    kd_r4 = atomicExch(static_cast<unsigned long "
			        "long*>(__cvta_global_to_generic(kd_r1)), static_cast<unsigned "
			        "long "
			        "long>(kd_r5));\n" },
			    { "atom.global.cas.b32 %r, [%rd], %s, 7;",
			        "    kd_r2 = atomicCAS(static_cast<unsigned "
			        "int*>(__cvta_global_to_generic(kd_r1)), kd_r3, "
			        "std::uint32_t{7u});\n" },
			    { "@%p red.global.inc.u32 [%rd], %s;",
			        "    if (kd_r0) atomicInc(static_cast<unsigned "
			        "int*>(__cvta_global_to_generic(kd_r1)), kd_r3);\n" },
			    { "atom.global.dec.u32 %r, [%rd], %s;",
			        "    kd_r2 = atomicDec(static_cast<unsigned "
			        "int*>(__cvta_global_to_generic(kd_r1)), kd_r3);\n" },
			    { "atom.global.max.u32 %r, [%rd], %s;",
			        "    kd_r2 = atomicMax(static_cast<unsigned "
			        "int*>(__cvta_global_to_generic(kd_r1)), kd_r3);\n" },
			    { "atom.global.min.s32 %r, [%rd], %s;",
			        "    kd_r2 = "
			        "static_cast<std::uint32_t>(atomicMin(static_cast<int*>(__cvta_"
			        "global_to_"
			        "generic(kd_r1)), kd_atomic_signed32(kd_r3)));\n" },
			    { "atom.global.max.s64 %x, [%rd], %y;",
			        "    kd_r4 = static_cast<std::uint64_t>(atomicMax(static_cast<long "
			        "long*>(__cvta_global_to_generic(kd_r1)), "
			        "kd_atomic_signed64(kd_r5)));\n" },
			    { "atom.global.add.f32 %r, [%rd], %s;",
			        "    kd_r2 = "
			        "__float_as_uint(atomicAdd(static_cast<float*>(__cvta_global_to_"
			        "generic("
			        "kd_r1)), __uint_as_float(kd_r3)));\n" },
			    { "atom.global.add.f64 %x, [%rd], %y;",
			        "    kd_r4 = "
			        "static_cast<std::uint64_t>(__double_as_longlong(atomicAdd(static_"
			        "cast<"
			        "double*>(__cvta_global_to_generic(kd_r1)), "
			        "__longlong_as_double(kd_atomic_signed64(kd_r5)))));\n" },
			};
			for ( const auto& item : cases )
			{
				SCOPED_TRACE( item.body );
				expect_contains( emit_body( item.body ), item.statement );
			}
		}

		TEST( Atomic, RendersSharedAndGenericPointers )
		{
			expect_contains( emit_body( "atom.shared.add.u32 %r, [%r+4], %s;" ),
			    "    kd_r2 = atomicAdd(static_cast<unsigned "
			    "int*>(__cvta_shared_to_generic(static_cast<std::uint64_t>(kd_r2) + "
			    "std::uint64_t{4ull})), kd_r3);\n" );
			expect_contains( emit_body( "atom.cas.b64 %x, [%rd], %x, %y;" ),
			    "    kd_r4 = atomicCAS(reinterpret_cast<unsigned long long*>(kd_r1), "
			    "static_cast<unsigned long long>(kd_r4), static_cast<unsigned long "
			    "long>(kd_r5));\n" );
			expect_contains( emit_body( "red.shared.add.f32 [%rd], %s;" ),
			    "    atomicAdd(static_cast<float*>(__cvta_shared_to_generic(kd_r1)), "
			    "__uint_as_float(kd_r3));\n" );
		}

		TEST( Atomic, DefinesSignedViewHelpersOnlyWhenUsed )
		{
			const auto output = emit_body( "atom.global.min.s32 %r, [%rd], %s;\n"
			                               "red.global.add.f64 [%rd], %y;" );
			expect_contains( output,
			    "\nstatic __device__ inline int kd_atomic_signed32(std::uint32_t "
			    "x)\n{\n"
			    "    return x <= 0x7fffffffu ? static_cast<int>(x) : "
			    "-static_cast<int>(~x) - "
			    "1;\n}\n" );
			expect_contains( output,
			    "\nstatic __device__ inline long long kd_atomic_signed64(std::uint64_t "
			    "x)\n{\n"
			    "    return x <= 0x7fffffffffffffffull ? static_cast<long long>(x) : "
			    "-static_cast<long long>(~x) - 1;\n}\n" );
			EXPECT_EQ( emit_body( "atom.global.add.u32 %r, [%rd], %s;" )
			               .find( "atomic_signed" ),
			    std::string::npos );
		}

		TEST( Atomic, DecodesSemanticsScopesAndNoFlushInAnyOrder )
		{
			const std::string_view body
			    = "atom.sys.acq_rel.shared.max.s32 %r, [%r], %s;\n"
			      "red.release.cluster.global.or.b64 [%rd], %y;\n"
			      "atom.add.global.noftz.f16 %h, [%rd], %g;";
			const auto text = module_text( body );
			const auto parsed = parse_module( text );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			const auto& instructions = parsed->entries.front().instructions;
			ASSERT_EQ( instructions.size(), 3u );
			const auto& maximum = std::get<atomic>( instructions[ 0 ].operation );
			EXPECT_EQ( maximum.semantics, atomic_semantics::acquire_release );
			EXPECT_EQ( maximum.scope, atomic_scope::system );
			EXPECT_EQ( maximum.space, memory_space::shared );
			EXPECT_EQ(
			    text.substr( maximum.scope_span.offset, maximum.scope_span.length ),
			    ".sys" );
			const auto& reduction = std::get<atomic>( instructions[ 1 ].operation );
			EXPECT_EQ( reduction.semantics, atomic_semantics::release );
			EXPECT_EQ( reduction.scope, atomic_scope::cluster );
			const auto& half = std::get<atomic>( instructions[ 2 ].operation );
			EXPECT_TRUE( half.no_flush );
			EXPECT_EQ( half.type, ( scalar_type{ type_class::floating_point, 16 } ) );
		}

		TEST( Atomic, AppliesSemanticsScopeAndHalfPrecisionNotes )
		{
			expect_lift_error( "atom.acquire.global.add.u32 %r, [%rd], %s;",
			    "atom.acquire.global.add.u32",
			    "'atom.acquire.global.add.u32' requires sm_70 or newer", "6.0",
			    "sm_62" );
			expect_lift_error( "red.release.gpu.global.add.u32 [%rd], %s;",
			    "red.release.gpu.global.add.u32",
			    "'red.release.gpu.global.add.u32' requires PTX 6.0 or newer", "5.0",
			    "sm_60" );
			expect_lift_error( "atom.sys.global.cas.b32 %r, [%rd], %s, %r;",
			    "atom.sys.global.cas.b32",
			    "'atom.sys.global.cas.b32' requires sm_60 or newer", "5.0", "sm_52" );
			expect_lift_error( "atom.cluster.global.add.u32 %r, [%rd], %s;",
			    "atom.cluster.global.add.u32",
			    "'atom.cluster.global.add.u32' requires sm_90 or newer" );
			expect_lift_error( "red.relaxed.cluster.global.and.b64 [%rd], %y;",
			    "red.relaxed.cluster.global.and.b64",
			    "'red.relaxed.cluster.global.and.b64' requires sm_90 or newer", "7.8",
			    "sm_89" );
			expect_lift_error( "atom.global.cas.b16 %h, [%rd], %g, %h;",
			    "atom.global.cas.b16",
			    "'atom.global.cas.b16' requires PTX 6.3 or newer", "6.2", "sm_70" );
			expect_lift_error( "atom.global.cas.b16 %h, [%rd], %g, %h;",
			    "atom.global.cas.b16", "'atom.global.cas.b16' requires sm_70 or newer",
			    "6.3", "sm_62" );
			expect_lift_error( "atom.global.add.noftz.f16 %h, [%rd], %g;",
			    "atom.global.add.noftz.f16",
			    "'atom.global.add.noftz.f16' requires sm_70 or newer", "6.3", "sm_62" );
			expect_lift_error( "red.global.add.noftz.f16x2 [%rd], %s;",
			    "red.global.add.noftz.f16x2",
			    "'red.global.add.noftz.f16x2' requires PTX 6.2 or newer", "6.1",
			    "sm_60" );
			expect_lift_error( "atom.global.add.noftz.bf16 %h, [%rd], %g;",
			    "atom.global.add.noftz.bf16",
			    "'atom.global.add.noftz.bf16' requires sm_90 or newer" );
			expect_lift_error( "red.global.add.noftz.bf16x2 [%rd], %s;",
			    "red.global.add.noftz.bf16x2",
			    "'red.global.add.noftz.bf16x2' requires sm_90 or newer", "7.8",
			    "sm_89" );
			expect_lift_error( "atom.global.add.noftz.f16 %h, [%rd], %s;", "%s",
			    "expected a 16-bit floating-point or bit-size register" );
			for ( const auto body : { "red.global.add.noftz.f16x2 [%rd], %s;",
			          "atom.gpu.shared.add.noftz.f16x2 %r, [%r], %s;" } )
			{
				const auto lifted = lift_body( body, "6.2", "sm_60" );
				EXPECT_TRUE( lifted ) << body << ": " << lifted.error().message;
			}
			for ( const auto body : { "atom.add.noftz.bf16 %h, [%rd], %g;",
			          "atom.acquire.cluster.shared::cta.cas.b16 %h, [%r], %g, %h;",
			          "red.release.cluster.add.u64 [%rd], %y;" } )
			{
				const auto lifted = lift_body( body, "7.8", "sm_90" );
				EXPECT_TRUE( lifted ) << body << ": " << lifted.error().message;
			}
		}

		std::string emit_sm90( std::string_view body )
		{
			const auto lifted = lift_body( body, "9.5", "sm_90" );
			if ( !lifted )
			{
				ADD_FAILURE() << lifted.error().message << "\n" << body;
				return {};
			}
			const auto output = cuda::emit_cuda( *lifted );
			if ( !output )
			{
				ADD_FAILURE() << output.error().message << "\n" << body;
				return {};
			}
			return *output;
		}

		TEST( Atomic, SpellsQualifiersCudaCannotExpressAsTheIdenticalInstruction )
		{
			struct example
			{
				std::string_view body;
				std::string_view expected;
			};
			constexpr example examples[]{
			    { "atom.acquire.global.inc.u32 %r, [%rd], %s;",
			        "asm volatile(\"atom.acquire.global.inc.u32 %0, [%1], %2;\" : "
			        "\"=r\"(" },
			    { "red.release.global.dec.u32 [%rd], %s;",
			        "asm volatile(\"red.release.global.dec.u32 [%0], %1;\" :  : "
			        "\"l\"(" },
			    { "atom.cluster.global.inc.u32 %r, [%rd], %s;",
			        "\"atom.cluster.global.inc.u32 %0, [%1], %2;\"" },
			    { "atom.acq_rel.global.add.noftz.f16 %h, [%rd], %g;",
			        "\"atom.acq_rel.global.add.noftz.f16 %0, [%1], %2;\" : \"=h\"(" },
			    { "red.cta.global.add.noftz.f16x2 [%rd], %s;",
			        "\"red.cta.global.add.noftz.f16x2 [%0], %1;\"" },
			    { "atom.sys.add.noftz.bf16 %h, [%rd], %g;",
			        "\"atom.sys.add.noftz.bf16 %0, [%1], %2;\"" },
			    { "red.relaxed.cluster.add.noftz.bf16x2 [%rd], %s;",
			        "\"red.relaxed.cluster.add.noftz.bf16x2 [%0], %1;\"" },
			    { "atom.global.add.L2::cache_hint.s32 %r, [%rd], %s, %x;",
			        "\"atom.global.add.L2::cache_hint.s32 %0, [%1], %2, %3;\" : "
			        "\"=r\"(" },
			    { "atom.global.exch.L2::cache_hint.b32 _, [%rd], %s, %x;",
			        "\"atom.global.exch.L2::cache_hint.b32 _, [%0], %1, %2;\" :  : "
			        "\"l\"(" },
			    { "red.shared.add.noftz.f32 [%r], %s;",
			        "\"red.shared.add.noftz.f32 [%0], %1;\" :  : \"l\"(" },
			    { ".reg .b128 %q; atom.global.exch.L2::cache_hint.b128 _, [%rd], %q, "
			      "%x;",
			        "atom.global.exch.L2::cache_hint.b128 _, [%0], b128_value, %3; }" },
			    { "red.global.add.v2.f32 [%rd], {%r, %s};",
			        "\"red.global.add.v2.f32 [%0], {%1, %2};\" :  : \"l\"(" },
			    { "atom.acquire.global.add.v2.f32 {%r, %s}, [%rd], {%r, %s};",
			        "\"atom.acquire.global.add.v2.f32 {%0, %1}, [%2], {%3, %4};\"" },
			    { "atom.global.max.noftz.v8.bf16 {%h, _, %h, %g, %h, %g, %h, %g}, "
			      "[%rd], "
			      "{%h, %g, %h, %g, %h, %g, %h, %g};",
			        "\"atom.global.max.noftz.v8.bf16 {%0, _, %1, %2, %3, %4, %5, %6}, "
			        "[%7], "
			        "{%8, %9, %10, %11, %12, %13, %14, %15};\" : \"=h\"(" },
			    { "red.global.min.noftz.L2::cache_hint.v4.f16x2 [%rd], {%r, %s, %r, "
			      "%s}, "
			      "%x;",
			        "\"red.global.min.noftz.L2::cache_hint.v4.f16x2 [%0], {%1, %2, %3, "
			        "%4}, "
			        "%5;\"" },
			    { "atom.global.add.noftz.v2.f32 _, [%rd], {%r, %s};",
			        "\"atom.global.add.noftz.v2.f32 _, [%0], {%1, %2};\"" },
			};
			for ( const auto& item : examples )
			{
				SCOPED_TRACE( item.body );
				const auto output = emit_sm90( item.body );
				expect_contains( output, item.expected );
				expect_contains( output, ": \"memory\")" );
			}
		}

		TEST( Atomic, RendersRelaxedFloatVectorAddsWithCudaAtomicAdd )
		{
			const auto returning = emit_sm90(
			    "atom.global.add.v4.f32 {%r, %s, %r, %s}, [%rd], {%s, %r, %s, %r};" );
			expect_contains( returning,
			    "const float4 kd_old = "
			    "atomicAdd(static_cast<float4*>(__cvta_global_to_generic(" );
			expect_contains( returning, "make_float4(__uint_as_float(" );
			expect_contains( returning, " = __float_as_uint(kd_old.w); }" );
			const auto system
			    = emit_sm90( "atom.sys.add.v2.f32 {_, %s}, [%rd], {%s, %r};" );
			expect_contains( system, "atomicAdd_system(reinterpret_cast<float2*>(" );
			expect_contains( system, " = __float_as_uint(kd_old.y); }" );
			EXPECT_EQ( system.find( "kd_old.x" ), std::string::npos ) << system;
			const auto discarded
			    = emit_sm90( "atom.cta.global.add.v2.f32 _, [%rd], {%s, %r};" );
			expect_contains( discarded, "{ atomicAdd_block(static_cast<float2*>(" );
			EXPECT_EQ( discarded.find( "kd_old" ), std::string::npos ) << discarded;
		}

		TEST( Atomic, LowersVectorsAndCachePoliciesToTheirIrFields )
		{
			const auto lifted
			    = lift_body( "atom.release.global.min.noftz.L2::cache_hint.v4.f16 {%h, "
			                 "_, %g, %h}, [%rd], "
			                 "{%g, %h, %g, %h}, %x;\n"
			                 "red.global.add.L2::cache_hint.u32 [%rd], %s, %y;",
			        "9.5", "sm_90" );
			ASSERT_TRUE( lifted ) << lifted.error().message;
			const auto& kernel = lifted->kernels.front();
			ASSERT_EQ( kernel.statements.size(), 2u );
			const auto& vector = std::get<ir::atomic_vector_update>(
			    kernel.statements[ 0 ].operation );
			EXPECT_EQ( vector.operation, ir::atomic_operation::half_minimum );
			EXPECT_EQ( vector.element, ir::width::b16 );
			EXPECT_EQ( vector.count, 4u );
			EXPECT_EQ( vector.destinations[ 0 ], ir::variable_id{ 6 } );
			EXPECT_FALSE( vector.destinations[ 1 ] );
			EXPECT_EQ( vector.destinations[ 2 ], ir::variable_id{ 7 } );
			EXPECT_FALSE( vector.destinations[ 4 ] );
			EXPECT_TRUE( vector.values[ 3 ] );
			EXPECT_FALSE( vector.values[ 4 ] );
			EXPECT_EQ( vector.order, ir::atomic_order::release );
			EXPECT_FALSE( vector.reduction );
			EXPECT_TRUE( vector.cache_policy );
			const auto& scalar
			    = std::get<ir::atomic_update>( kernel.statements[ 1 ].operation );
			EXPECT_TRUE( scalar.reduction );
			EXPECT_TRUE( scalar.cache_policy );
			EXPECT_FALSE( scalar.destination );
		}

		TEST( Atomic, LowersSemanticsAndScopesToOrderAndScope )
		{
			struct lowering
			{
				std::string_view body;
				ir::atomic_order order;
				ir::atomic_scope scope;
			};
			constexpr lowering cases[]{
			    { "atom.global.add.u32 %r, [%rd], %s;", ir::atomic_order::relaxed,
			        ir::atomic_scope::device },
			    { "atom.relaxed.gpu.global.add.u32 %r, [%rd], %s;",
			        ir::atomic_order::relaxed, ir::atomic_scope::device },
			    { "atom.acquire.global.add.u32 %r, [%rd], %s;",
			        ir::atomic_order::acquire, ir::atomic_scope::device },
			    { "red.release.cta.global.add.u32 [%rd], %s;",
			        ir::atomic_order::release, ir::atomic_scope::block },
			    { "atom.acq_rel.sys.global.add.u32 %r, [%rd], %s;",
			        ir::atomic_order::acquire_release, ir::atomic_scope::system },
			    { "atom.cluster.global.add.u32 %r, [%rd], %s;",
			        ir::atomic_order::relaxed, ir::atomic_scope::cluster },
			};
			for ( const auto& item : cases )
			{
				SCOPED_TRACE( item.body );
				const auto lifted = lift_body( item.body, "9.5", "sm_90" );
				ASSERT_TRUE( lifted ) << lifted.error().message;
				const auto& update = std::get<ir::atomic_update>(
				    lifted->kernels.front().statements.front().operation );
				EXPECT_EQ( update.order, item.order );
				EXPECT_EQ( update.scope, item.scope );
			}
			const auto swapped
			    = lift_body( "atom.acquire.cta.global.cas.b16 %h, [%rd], %g, %h;" );
			ASSERT_TRUE( swapped ) << swapped.error().message;
			const auto& swap = std::get<ir::atomic_compare_exchange>(
			    swapped->kernels.front().statements.front().operation );
			EXPECT_EQ( swap.order, ir::atomic_order::acquire );
			EXPECT_EQ( swap.scope, ir::atomic_scope::block );
			EXPECT_EQ( swapped->kernels.front().expressions[ swap.desired.index ].type,
			    ir::width::b16 );
			for ( const auto& [ body, operation ] :
			    { std::pair{ "atom.global.add.noftz.f16 %h, [%rd], %g;",
			          ir::atomic_operation::half_add },
			        std::pair{ "red.global.add.noftz.f16x2 [%rd], %s;",
			            ir::atomic_operation::half_add },
			        std::pair{ "red.global.add.noftz.bf16 [%rd], %g;",
			            ir::atomic_operation::brain_float_add },
			        std::pair{ "atom.global.add.noftz.bf16x2 %r, [%rd], %s;",
			            ir::atomic_operation::brain_float_add } } )
			{
				SCOPED_TRACE( body );
				const auto lifted = lift_body( body, "9.5", "sm_90" );
				ASSERT_TRUE( lifted ) << lifted.error().message;
				EXPECT_EQ(
				    std::get<ir::atomic_update>(
				        lifted->kernels.front().statements.front().operation )
				        .operation,
				    operation );
			}
		}

		TEST( Atomic, RendersScopedVariantsAndOrderedBuiltins )
		{
			struct rendering
			{
				std::string_view body;
				std::string_view statement;
			};
			constexpr rendering cases[]{
			    { "atom.cta.global.add.u32 %r, [%rd], %s;",
			        "    kd_r2 = atomicAdd_block(static_cast<unsigned "
			        "int*>(__cvta_global_to_generic(kd_r1)), kd_r3);\n" },
			    { "red.relaxed.sys.global.inc.u32 [%rd], %s;",
			        "    atomicInc_system(static_cast<unsigned "
			        "int*>(__cvta_global_to_generic(kd_r1)), kd_r3);\n" },
			    { "atom.sys.global.cas.b64 %x, [%rd], %x, %y;",
			        "    kd_r4 = atomicCAS_system(static_cast<unsigned long "
			        "long*>(__cvta_global_to_generic(kd_r1)), static_cast<unsigned "
			        "long "
			        "long>(kd_r4), static_cast<unsigned long long>(kd_r5));\n" },
			    { "atom.acquire.global.add.u32 %r, [%rd], %s;",
			        "    kd_r2 = __nv_atomic_fetch_add(static_cast<unsigned "
			        "int*>(__cvta_global_to_generic(kd_r1)), kd_r3, "
			        "__NV_ATOMIC_ACQUIRE, "
			        "__NV_THREAD_SCOPE_DEVICE);\n" },
			    { "red.release.cta.global.add.f32 [%rd], %s;",
			        "    "
			        "__nv_atomic_fetch_add(static_cast<float*>(__cvta_global_to_"
			        "generic("
			        "kd_r1)), __uint_as_float(kd_r3), __NV_ATOMIC_RELEASE, "
			        "__NV_THREAD_SCOPE_BLOCK);\n" },
			    { "atom.acq_rel.sys.global.max.s64 %x, [%rd], %y;",
			        "    kd_r4 = "
			        "static_cast<std::uint64_t>(__nv_atomic_fetch_max(static_"
			        "cast<long long*>(__cvta_global_to_generic(kd_r1)), "
			        "kd_atomic_signed64(kd_r5), __NV_ATOMIC_ACQ_REL, "
			        "__NV_THREAD_SCOPE_SYSTEM));\n" },
			    { "atom.relaxed.cluster.global.xor.b32 %r, [%rd], %s;",
			        "    kd_r2 = __nv_atomic_fetch_xor(static_cast<unsigned "
			        "int*>(__cvta_global_to_generic(kd_r1)), kd_r3, "
			        "__NV_ATOMIC_RELAXED, "
			        "__NV_THREAD_SCOPE_CLUSTER);\n" },
			    { "atom.acquire.global.exch.b64 _, [%rd], %y;",
			        "    __nv_atomic_exchange_n(static_cast<unsigned long "
			        "long*>(__cvta_global_to_generic(kd_r1)), static_cast<unsigned "
			        "long "
			        "long>(kd_r5), __NV_ATOMIC_ACQUIRE, __NV_THREAD_SCOPE_DEVICE);\n" },
			    { "atom.acq_rel.cta.global.cas.b32 %r, [%rd], %s, %r;",
			        "    { unsigned int kd_expected = kd_r3; "
			        "__nv_atomic_compare_exchange_n(static_cast<unsigned "
			        "int*>(__cvta_global_to_generic(kd_r1)), &kd_expected, kd_r2, "
			        "false, "
			        "__NV_ATOMIC_ACQ_REL, __NV_ATOMIC_ACQUIRE, "
			        "__NV_THREAD_SCOPE_BLOCK); "
			        "kd_r2 = kd_expected; };\n" },
			    { "@%p atom.release.global.cas.b64 _, [%rd], %y, 1;",
			        "    if (kd_r0) { unsigned long long kd_expected = kd_r5; "
			        "__nv_atomic_compare_exchange_n(static_cast<unsigned long "
			        "long*>(__cvta_global_to_generic(kd_r1)), &kd_expected, "
			        "static_cast<unsigned long long>(std::uint64_t{1ull}), false, "
			        "__NV_ATOMIC_RELEASE, __NV_ATOMIC_RELAXED, "
			        "__NV_THREAD_SCOPE_DEVICE); "
			        "};\n" },
			    { "atom.global.cas.b16 %h, [%rd], %g, %h;",
			        "    kd_r6 = atomicCAS(static_cast<unsigned "
			        "short*>(__cvta_global_to_generic(kd_r1)), kd_r7, kd_r6);\n" },
			    { "atom.sys.global.cas.b16 %h, [%rd], %g, %h;",
			        "    { unsigned short kd_expected = kd_r7; "
			        "__nv_atomic_compare_exchange_n(static_cast<unsigned "
			        "short*>(__cvta_global_to_generic(kd_r1)), &kd_expected, kd_r6, "
			        "false, "
			        "__NV_ATOMIC_RELAXED, __NV_ATOMIC_RELAXED, "
			        "__NV_THREAD_SCOPE_SYSTEM); "
			        "kd_r6 = kd_expected; };\n" },
			    { "atom.global.add.noftz.f16 %h, [%rd], %g;",
			        "    kd_r6 = "
			        "__half_as_ushort(atomicAdd(static_cast<__half*>(__cvta_"
			        "global_to_generic(kd_r1)), __ushort_as_half(kd_r7)));\n" },
			    { "red.shared.add.noftz.f16x2 [%r], %s;",
			        "    "
			        "atomicAdd(static_cast<__half2*>(__cvta_shared_to_generic(static_"
			        "cast<std::uint64_t>(kd_r2))), kd_atomic_half2(kd_r3));\n" },
			    { "atom.add.noftz.bf16 %h, [%rd], %g;",
			        "    kd_r6 = "
			        "__bfloat16_as_ushort(atomicAdd(reinterpret_cast<__nv_bfloat16*>("
			        "kd_r1)"
			        ", __ushort_as_bfloat16(kd_r7)));\n" },
			    { "atom.global.add.noftz.bf16x2 %r, [%rd], %s;",
			        "    kd_r2 = "
			        "kd_atomic_bfloat162_bits(atomicAdd(static_cast<__nv_bfloat162*>(__"
			        "cvta_global_to_generic(kd_r1)), kd_atomic_bfloat162(kd_r3)));\n" },
			};
			for ( const auto& item : cases )
			{
				SCOPED_TRACE( item.body );
				expect_contains( emit_sm90( item.body ), item.statement );
			}
		}

		TEST( Atomic, DefinesHalfPrecisionViewsOnlyWhenUsed )
		{
			const auto half = emit_body( "atom.global.add.noftz.f16x2 %r, [%rd], %s;" );
			expect_contains( half, "\n#include <cuda_fp16.h>\n" );
			expect_contains( half,
			    "\nstatic __device__ inline __half2 kd_atomic_half2(std::uint32_t "
			    "x)\n{\n"
			    "    return __halves2half2(__ushort_as_half(static_cast<unsigned "
			    "short>(x)), __ushort_as_half(static_cast<unsigned short>(x >> "
			    "16)));\n}\n" );
			expect_contains( half,
			    "\nstatic __device__ inline std::uint32_t kd_atomic_half2_bits(__half2 "
			    "x)\n{\n    return "
			    "static_cast<std::uint32_t>(__half_as_ushort(__low2half(x))) | "
			    "static_cast<std::uint32_t>(__half_as_ushort(__high2half(x))) << "
			    "16;\n}\n" );
			EXPECT_EQ( half.find( "cuda_bf16" ), std::string::npos );
			const auto scalar = emit_body( "red.global.add.noftz.f16 [%rd], %g;" );
			expect_contains( scalar, "\n#include <cuda_fp16.h>\n" );
			EXPECT_EQ( scalar.find( "kd_atomic_half2" ), std::string::npos );
			EXPECT_EQ(
			    emit_body( "atom.global.add.u32 %r, [%rd], %s;" ).find( "cuda_fp16" ),
			    std::string::npos );
		}
	}
}
