#include <kerneldec/cuda/emit.hh>
#include <kerneldec/ptx/lift.hh>

#include <gtest/gtest.h>

#include <array>
#include <string>
#include <string_view>
#include <utility>
#include <variant>

namespace kerneldec::ptx
{
	namespace
	{
		std::string module_text( std::string_view body, std::string_view version = "9.5",
		    std::string_view target = "sm_80" )
		{
			return ".version " + std::string( version ) + "\n.target "
			    + std::string( target )
			    + "\n.address_size 64\n.visible .entry kernel()\n{\n"
			      ".reg .b16 %h; .reg .b32 %r; .reg .b64 %rd;\n"
			    + std::string( body ) + "\n}";
		}

		const move_special_register& decoded( const module& parsed )
		{
			return std::get<move_special_register>(
			    parsed.entries.at( 0 ).instructions.at( 0 ).operation );
		}

		void expect_parse_error(
		    std::string_view body, std::string_view offending, std::string_view message )
		{
			const auto text = module_text( body );
			const auto parsed = parse_module( text );
			ASSERT_FALSE( parsed ) << text;
			EXPECT_EQ( parsed.error().message, message );
			EXPECT_EQ(
			    text.substr( parsed.error().span.offset, parsed.error().span.length ),
			    offending );
		}

		void expect_lift_error( std::string_view body, std::string_view message,
		    std::string_view version = "9.5", std::string_view target = "sm_80" )
		{
			const auto text = module_text( body, version, target );
			const auto parsed = parse_module( text );
			ASSERT_TRUE( parsed ) << parsed.error().message << "\n" << text;
			const auto lifted = lift( *parsed );
			ASSERT_FALSE( lifted ) << text;
			EXPECT_EQ( lifted.error().message, message );
			const auto opcode = body.substr( 0, body.find( ' ' ) );
			EXPECT_EQ(
			    text.substr( lifted.error().span.offset, lifted.error().span.length ),
			    opcode );
		}

		ir::kernel lift_body( std::string_view body )
		{
			const auto parsed = parse_module( module_text( body ) );
			EXPECT_TRUE( parsed ) << parsed.error().message;
			auto lifted = lift( *parsed );
			EXPECT_TRUE( lifted ) << lifted.error().message;
			return std::move( lifted->kernels.at( 0 ) );
		}

		std::string emit_body( std::string_view body )
		{
			const auto parsed = parse_module( module_text( body ) );
			EXPECT_TRUE( parsed ) << parsed.error().message;
			const auto lifted = lift( *parsed );
			EXPECT_TRUE( lifted ) << lifted.error().message;
			const auto output = cuda::emit_cuda( *lifted );
			EXPECT_TRUE( output ) << output.error().message;
			return *output;
		}

		struct scalar_register
		{
			std::string_view name;
			special_register_kind kind;
			std::string_view reg;
			std::string_view type;
		};

		constexpr std::array scalar_registers{
		    scalar_register{ "%laneid", special_register_kind::laneid, "%r", "u32" },
		    scalar_register{ "%warpid", special_register_kind::warpid, "%r", "u32" },
		    scalar_register{ "%nwarpid", special_register_kind::nwarpid, "%r", "u32" },
		    scalar_register{ "%smid", special_register_kind::smid, "%r", "u32" },
		    scalar_register{ "%nsmid", special_register_kind::nsmid, "%r", "u32" },
		    scalar_register{ "%gridid", special_register_kind::gridid, "%rd", "u64" },
		    scalar_register{
		        "%lanemask_eq", special_register_kind::lanemask_eq, "%r", "u32" },
		    scalar_register{
		        "%lanemask_le", special_register_kind::lanemask_le, "%r", "u32" },
		    scalar_register{
		        "%lanemask_lt", special_register_kind::lanemask_lt, "%r", "u32" },
		    scalar_register{
		        "%lanemask_ge", special_register_kind::lanemask_ge, "%r", "u32" },
		    scalar_register{
		        "%lanemask_gt", special_register_kind::lanemask_gt, "%r", "u32" },
		    scalar_register{ "%clock", special_register_kind::clock, "%r", "u32" },
		    scalar_register{ "%clock_hi", special_register_kind::clock_hi, "%r", "u32" },
		    scalar_register{ "%clock64", special_register_kind::clock64, "%rd", "u64" },
		    scalar_register{
		        "%globaltimer", special_register_kind::globaltimer, "%rd", "u64" },
		    scalar_register{
		        "%globaltimer_lo", special_register_kind::globaltimer_lo, "%r", "u32" },
		    scalar_register{
		        "%globaltimer_hi", special_register_kind::globaltimer_hi, "%r", "u32" },
		    scalar_register{ "%dynamic_smem_size", special_register_kind::dynamic_smem_size,
		        "%r", "u32" },
		    scalar_register{
		        "%total_smem_size", special_register_kind::total_smem_size, "%r", "u32" },
		    scalar_register{ "%reserved_smem_offset_begin",
		        special_register_kind::reserved_smem_offset_begin, "%r", "b32" },
		    scalar_register{ "%reserved_smem_offset_end",
		        special_register_kind::reserved_smem_offset_end, "%r", "b32" },
		    scalar_register{ "%reserved_smem_offset_cap",
		        special_register_kind::reserved_smem_offset_cap, "%r", "b32" },
		    scalar_register{
		        "%aggr_smem_size", special_register_kind::aggr_smem_size, "%r", "u32" },
		    scalar_register{ "%current_graph_exec",
		        special_register_kind::current_graph_exec, "%rd", "u64" },
		    scalar_register{ "%locality_domain_id",
		        special_register_kind::locality_domain_id, "%r", "u32" },
		    scalar_register{ "%locality_domain_supplemental_sm",
		        special_register_kind::locality_domain_supplemental_sm, "%r", "u32" },
		};

		std::string_view target_of( special_register_kind kind )
		{
			switch ( kind )
			{
			case special_register_kind::aggr_smem_size:
				return "sm_90";
			case special_register_kind::locality_domain_id:
			case special_register_kind::locality_domain_supplemental_sm:
				return "sm_100";
			default:
				return "sm_80";
			}
		}

		TEST( SpecialRegisters, DecodesEveryScalarRegisterWithItsSpan )
		{
			for ( const auto& item : scalar_registers )
			{
				SCOPED_TRACE( item.name );
				const auto text = module_text( "mov." + std::string( item.type )
				        + " " + std::string( item.reg ) + ", "
				        + std::string( item.name ) + ";",
				    "9.5", target_of( item.kind ) );
				const auto parsed = parse_module( text );
				ASSERT_TRUE( parsed ) << parsed.error().message;
				const auto& value = decoded( *parsed );
				EXPECT_EQ( value.source.kind, item.kind );
				EXPECT_EQ( text.substr(
				               value.source.span.offset, value.source.span.length ),
				    item.name );
				const auto lifted = lift( *parsed );
				EXPECT_TRUE( lifted ) << lifted.error().message;
			}
		}

		TEST( SpecialRegisters, DecodesEveryEnvironmentRegisterIndex )
		{
			for ( unsigned index = 0; index < 32; ++index )
			{
				const auto name = "%envreg" + std::to_string( index );
				const auto parsed
				    = parse_module( module_text( "mov.b32 %r, " + name + ";" ) );
				ASSERT_TRUE( parsed ) << parsed.error().message;
				EXPECT_EQ(
				    decoded( *parsed ).source.kind, special_register_kind::envreg );
				EXPECT_EQ( decoded( *parsed ).source.index, index );
			}
			for ( const auto* name : { "%envreg32", "%envreg05" } )
			{
				EXPECT_FALSE( parse_module(
				    module_text( "mov.b32 %r, " + std::string( name ) + ";" ) ) )
				    << name << " is not predefined and was never declared";
			}
		}

		TEST( SpecialRegisters, DecodesNumberedPerformanceAndReservedRegisters )
		{
			struct numbered
			{
				std::string_view name;
				special_register_kind kind;
				unsigned index;
				std::string_view move;
			};
			for ( const auto& item :
			    { numbered{ "%pm0", special_register_kind::performance_monitor, 0,
			          "mov.u32 %r, " },
			        numbered{ "%pm7", special_register_kind::performance_monitor, 7,
			            "mov.u32 %r, " },
			        numbered{ "%pm3_64", special_register_kind::performance_monitor64,
			            3, "mov.u64 %rd, " },
			        numbered{ "%reserved_smem_offset_1",
			            special_register_kind::reserved_smem_offset, 1,
			            "mov.b32 %r, " } } )
			{
				SCOPED_TRACE( item.name );
				const auto parsed = parse_module( module_text(
				    std::string( item.move ) + std::string( item.name ) + ";" ) );
				ASSERT_TRUE( parsed ) << parsed.error().message;
				EXPECT_EQ( decoded( *parsed ).source.kind, item.kind );
				EXPECT_EQ( decoded( *parsed ).source.index, item.index );
				EXPECT_TRUE( lift( *parsed ) );
			}
			for ( const auto* name :
			    { "%pm8", "%pm0_32", "%pm", "%reserved_smem_offset_2", "%pm01" } )
			{
				EXPECT_FALSE( parse_module(
				    module_text( "mov.u32 %r, " + std::string( name ) + ";" ) ) )
				    << name << " is not predefined and was never declared";
			}
		}

		TEST( SpecialRegisters, RejectsUnsupportedAndMalformedRegistersAtTheirSpan )
		{
			for ( const std::string_view name :
			    { "%perctamemoryoffset", "%perctamemorysize" } )
			{
				expect_parse_error( "mov.u32 %r, " + std::string( name ) + ";",
				    name,
				    "unsupported special register '" + std::string( name ) + "'" );
			}
			expect_parse_error( "mov.u32 %r, %laneid.x;", "%laneid.x",
			    "special register '%laneid' has no components" );
			expect_parse_error( "mov.u32 %r, %envreg3.y;", "%envreg3.y",
			    "special register '%envreg3' has no components" );
		}

		TEST( SpecialRegisters, EnforcesIsaTypesVersionsAndTargets )
		{
			expect_lift_error(
			    "mov.u64 %rd, %laneid;", "'mov.u64' does not support type .u64" );
			expect_lift_error(
			    "mov.u16 %h, %clock;", "'mov.u16' does not support type .u16" );
			expect_lift_error(
			    "mov.u32 %r, %clock64;", "'mov.u32' does not support type .u32" );
			expect_lift_error(
			    "mov.u32 %r, %globaltimer;", "'mov.u32' does not support type .u32" );
			expect_lift_error(
			    "mov.u64 %rd, %tid.x;", "'mov.u64' does not support type .u64" );
			expect_lift_error( "mov.u32 %r, %clock_hi;",
			    "'mov.u32' requires PTX 5.0 or newer", "4.3", "sm_20" );
			expect_lift_error( "mov.u32 %r, %total_smem_size;",
			    "'mov.u32' requires PTX 4.1 or newer", "4.0", "sm_20" );
			expect_lift_error( "mov.u64 %rd, %gridid;",
			    "'mov.u64' requires PTX 3.0 or newer", "2.3", "sm_20" );
			expect_lift_error( "mov.u64 %rd, %globaltimer;",
			    "'mov.u64' requires PTX 3.1 or newer", "3.0", "sm_30" );
			expect_lift_error( "mov.u32 %r, %globaltimer_lo;",
			    "'mov.u32' requires sm_30 or newer", "9.5", "sm_20" );
			for ( const auto* name : { "%nwarpid", "%nsmid", "%lanemask_eq",
			          "%clock_hi", "%dynamic_smem_size" } )
			{
				expect_lift_error( "mov.u32 %r, " + std::string( name ) + ";",
				    "'mov.u32' requires sm_20 or newer", "5.0", "sm_10" );
			}
			const auto legacy = parse_module( module_text(
			    "mov.u16 %h, %ctaid.y; mov.s16 %h, %gridid; mov.b32 %r, %gridid;"
			    "mov.u32 %r, %laneid; mov.u32 %r, %clock; mov.b32 %r, %envreg0;",
			    "2.3", "sm_10" ) );
			ASSERT_TRUE( legacy ) << legacy.error().message;
			expect_lift_error( "mov.u32 %r, %pm4;",
			    "'mov.u32' requires PTX 3.0 or newer", "2.3", "sm_20" );
			expect_lift_error( "mov.u32 %r, %pm4;", "'mov.u32' requires sm_20 or newer",
			    "3.0", "sm_10" );
			expect_lift_error( "mov.u64 %rd, %pm0_64;",
			    "'mov.u64' requires sm_50 or newer", "9.5", "sm_30" );
			expect_lift_error(
			    "mov.u32 %r, %pm0_64;", "'mov.u32' does not support type .u32" );
			expect_lift_error( "mov.u32 %r, %reserved_smem_offset_0;",
			    "'mov.u32' requires PTX 7.6 or newer", "7.5", "sm_80" );
			expect_lift_error( "mov.u32 %r, %reserved_smem_offset_cap;",
			    "'mov.u32' requires sm_80 or newer", "9.5", "sm_75" );
			expect_lift_error(
			    "mov.u32 %r, %aggr_smem_size;", "'mov.u32' requires sm_90 or newer" );
			expect_lift_error( "mov.u64 %rd, %current_graph_exec;",
			    "'mov.u64' requires PTX 8.0 or newer", "7.8", "sm_80" );
			expect_lift_error( "mov.u32 %r, %current_graph_exec;",
			    "'mov.u32' does not support type .u32" );
			expect_lift_error( "mov.u32 %r, %locality_domain_id;",
			    "'mov.u32' requires PTX 9.5 or newer", "9.4", "sm_100" );
			expect_lift_error( "mov.u32 %r, %locality_domain_supplemental_sm;",
			    "'mov.u32' requires sm_100 or newer", "9.5", "sm_90" );
			const auto counters = parse_module(
			    module_text( "mov.u32 %r, %pm3; mov.b32 %r, %pm2;", "2.3", "sm_10" ) );
			ASSERT_TRUE( counters ) << counters.error().message;
			EXPECT_TRUE( lift( *counters ) );
			EXPECT_TRUE( lift( *legacy ) );
		}

		TEST( SpecialRegisters, LowersNaturalWidthReadsAndTruncatesLegacyReads )
		{
			const auto kernel = lift_body(
			    "mov.u16 %h, %tid.x; mov.u32 %r, %gridid; mov.u64 %rd, %clock64; "
			    "mov.b32 %r, %envreg7;" );
			ASSERT_EQ( kernel.statements.size(), 4u );
			const auto value_of = [ & ]( std::size_t index ) -> const ir::expression&
			{
				const auto& assigned
				    = std::get<ir::assign>( kernel.statements[ index ].operation );
				return kernel.expressions.at( assigned.value.index );
			};
			const auto read_under
			    = [ & ]( const ir::expression& value ) -> const ir::expression&
			{
				return kernel.expressions.at(
				    std::get<ir::truncate>( value.operation ).value.index );
			};
			const auto& thread = read_under( value_of( 0 ) );
			EXPECT_EQ( value_of( 0 ).type, ir::width::b16 );
			EXPECT_EQ( thread.type, ir::width::b32 );
			EXPECT_EQ( std::get<ir::builtin_read>( thread.operation ).kind,
			    ir::builtin::thread_index );
			const auto& grid = read_under( value_of( 1 ) );
			EXPECT_EQ( value_of( 1 ).type, ir::width::b32 );
			EXPECT_EQ( grid.type, ir::width::b64 );
			EXPECT_EQ( std::get<ir::builtin_read>( grid.operation ).kind,
			    ir::builtin::grid_launch );
			EXPECT_EQ( value_of( 2 ).type, ir::width::b64 );
			EXPECT_EQ( std::get<ir::builtin_read>( value_of( 2 ).operation ).kind,
			    ir::builtin::clock64 );
			const auto& environment
			    = std::get<ir::builtin_read>( value_of( 3 ).operation );
			EXPECT_EQ( environment.kind, ir::builtin::environment );
			EXPECT_EQ( environment.index, 7u );
		}

		TEST( SpecialRegisters, ReadsZeroForLegacyAndWholeCoordinateFourthLanes )
		{
			const auto kernel = lift_body(
			    ".reg .v4 .b32 %v; mov.u16 %h, %tid.w; "
			    "mov.v4.b32 %v, %ntid; mov.v4.b32 %v, {%ctaid.w,%r,%laneid,%tid.z};" );
			ASSERT_EQ( kernel.statements.size(), 3u );
			const auto& legacy
			    = std::get<ir::assign>( kernel.statements[ 0 ].operation );
			const auto& whole
			    = std::get<ir::assign_elements>( kernel.statements[ 1 ].operation );
			const auto& mixed
			    = std::get<ir::assign_elements>( kernel.statements[ 2 ].operation );
			ASSERT_EQ( whole.count, 4u );
			ASSERT_EQ( mixed.count, 4u );
			EXPECT_EQ(
			    kernel.expressions.at( legacy.value.index ).type, ir::width::b16 );
			for ( const auto id :
			    { legacy.value, whole.values[ 3 ], mixed.values[ 0 ] } )
			{
				const auto& value = kernel.expressions.at( id.index );
				EXPECT_EQ( std::get<ir::constant>( value.operation ).value, 0u );
			}
			const auto& thread = kernel.expressions.at( mixed.values[ 3 ].index );
			EXPECT_EQ( std::get<ir::builtin_read>( thread.operation ).kind,
			    ir::builtin::thread_index );
		}

		TEST( SpecialRegisters, RendersBuiltinsAndExactInlineAssemblyReads )
		{
			const auto output = emit_body(
			    "mov.u32 %r, %laneid; mov.u32 %r, %smid; mov.u32 %r, %clock; "
			    "mov.u64 %rd, %clock64; mov.u64 %rd, %gridid; mov.b32 %r, %envreg31; "
			    "mov.u32 %r, %laneid;" );
			for ( const std::string_view expected :
			    { "static_cast<std::uint32_t>(clock())",
			        "static_cast<std::uint64_t>(clock64())", "kd_laneid()", "kd_smid()",
			        "kd_gridid()", "kd_envreg31()",
			        "static __device__ inline std::uint32_t kd_laneid()\n{\n    "
			        "std::uint32_t "
			        "value;\n    asm(\"mov.u32 %0, %%laneid;\" : \"=r\"(value));\n    "
			        "return "
			        "value;\n}\n",
			        "asm volatile(\"mov.u32 %0, %%smid;\" : \"=r\"(value));",
			        "static __device__ inline std::uint64_t kd_gridid()",
			        "asm(\"mov.u64 %0, %%gridid;\" : \"=l\"(value));",
			        "asm(\"mov.u32 %0, %%envreg31;\" : \"=r\"(value));" } )
			{
				EXPECT_TRUE( output.contains( expected ) ) << expected << "\n"
				                                           << output;
			}
			const auto helper = std::string_view( "std::uint32_t kd_laneid()" );
			EXPECT_EQ( output.find( helper ), output.rfind( helper ) )
			    << "helper emitted once";
		}

		TEST( SpecialRegisters, RendersPerformanceReservedAndGraphReads )
		{
			const auto text = module_text(
			    "mov.u32 %r, %pm5; mov.u64 %rd, %pm5_64; mov.u32 %r, "
			    "%reserved_smem_offset_1; "
			    "mov.u32 %r, %reserved_smem_offset_end; mov.u32 %r, %aggr_smem_size; "
			    "mov.u64 %rd, %current_graph_exec; mov.u32 %r, %locality_domain_id;",
			    "9.5", "sm_100" );
			const auto parsed = parse_module( text );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			const auto lifted = lift( *parsed );
			ASSERT_TRUE( lifted ) << lifted.error().message;
			const auto output = cuda::emit_cuda( *lifted );
			ASSERT_TRUE( output ) << output.error().message;
			for ( const std::string_view expected :
			    { "asm volatile(\"mov.u32 %0, %%pm5;\" : \"=r\"(value));",
			        "asm volatile(\"mov.u64 %0, %%pm5_64;\" : \"=l\"(value));",
			        "kd_pm5()", "kd_pm5_64()", "kd_reserved_smem_offset_1()",
			        "asm(\"mov.u32 %0, %%reserved_smem_offset_1;\" : \"=r\"(value));",
			        "asm(\"mov.u32 %0, %%reserved_smem_offset_end;\" : \"=r\"(value));",
			        "asm(\"mov.u32 %0, %%locality_domain_id;\" : \"=r\"(value));",
			        "cuda::ptx::get_sreg_aggr_smem_size()",
			        "cuda::ptx::get_sreg_current_graph_exec()",
			        "#include <cuda/ptx>" } )
			{
				EXPECT_TRUE( output->contains( expected ) ) << expected << "\n"
				                                            << *output;
			}
		}
	}
}
