#include <kerneldec/ptx/module.hh>

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace kerneldec::ptx
{
	namespace
	{
		constexpr std::string_view header
		    = ".version 9.5\n.target sm_80\n.address_size 64\n";
		constexpr std::string_view registers
		    = ".reg .pred %p; .reg .b32 %r, %s; .reg .b64 %rd, %sd;\n";
		struct named_type
		{
			std::string_view name;
			scalar_type type;
		};
		constexpr std::array scalar_types{ named_type{ "b8", { type_class::bit, 8 } },
		    named_type{ "b16", { type_class::bit, 16 } },
		    named_type{ "b32", { type_class::bit, 32 } },
		    named_type{ "b64", { type_class::bit, 64 } },
		    named_type{ "u8", { type_class::unsigned_integer, 8 } },
		    named_type{ "u16", { type_class::unsigned_integer, 16 } },
		    named_type{ "u32", { type_class::unsigned_integer, 32 } },
		    named_type{ "u64", { type_class::unsigned_integer, 64 } },
		    named_type{ "s8", { type_class::signed_integer, 8 } },
		    named_type{ "s16", { type_class::signed_integer, 16 } },
		    named_type{ "s32", { type_class::signed_integer, 32 } },
		    named_type{ "s64", { type_class::signed_integer, 64 } },
		    named_type{ "f16", { type_class::floating_point, 16 } },
		    named_type{ "f32", { type_class::floating_point, 32 } },
		    named_type{ "f64", { type_class::floating_point, 64 } },
		    named_type{ "pred", { type_class::predicate, 1 } } };

		std::string module_text( std::string_view body,
		    std::string_view parameters = ".param .u32 n, .param .u64 ptr" )
		{
			return std::string( header ) + ".visible .entry kernel("
			    + std::string( parameters ) + ") {\n" + std::string( body ) + "\n}";
		}

		std::string instructions( std::string_view body )
		{
			return module_text( std::string( registers ) + std::string( body ) );
		}

		void expect_span( std::string_view text, source_span span, std::string_view value )
		{
			EXPECT_EQ( text.substr( span.offset, span.length ), value );
		}

		void expect_error(
		    const std::string& text, std::string_view offending, std::string_view message )
		{
			const auto parsed = parse_module( text );
			ASSERT_FALSE( parsed ) << text;
			const auto offset = text.rfind( offending );
			ASSERT_NE( offset, std::string::npos );
			EXPECT_EQ( parsed.error().span.offset, offset ) << parsed.error().message;
			EXPECT_EQ( parsed.error().span.length, offending.size() )
			    << parsed.error().message;
			EXPECT_EQ( parsed.error().message, message );
		}

		TEST( Module, BindsLegacyThreadStorageAtEachKernelDeclaration )
		{
			constexpr std::string_view text
			    = ".version 2.3\n.target sm_20\n.address_size 64\n"
			      ".reg .b32 %t<3>; .local .align 4 .b32 scratch[8];\n"
			      ".visible .entry first() {\n"
			      "  { .reg .b32 %t1; .local .b32 scratch[2];\n"
			      "    ld.local.b32 %t1, scratch[1]; }\n"
			      "  ld.local.b32 %t1, scratch[%t0]; ret; }\n"
			      ".global .u32 output; .reg .v2 .b32 %v<2>; .local .u16 extra;\n"
			      ".visible .entry second() {\n"
			      "  .reg .b32 %t1; ld.local.b32 %t1, [scratch+8];\n"
			      "  mov.b32 %v1.y, %t2; ret; }\n";
			const auto parsed = parse_module( text );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			ASSERT_EQ( parsed->variables.size(), 1u );
			EXPECT_EQ( parsed->variables.front().name, "output" );
			ASSERT_EQ( parsed->entries.size(), 2u );
			const auto& first = parsed->entries[ 0 ];
			const auto& second = parsed->entries[ 1 ];
			EXPECT_EQ( first.module_variables, 0u );
			EXPECT_EQ( second.module_variables, 1u );
			ASSERT_EQ( first.registers.size(), 4u );
			ASSERT_EQ( second.registers.size(), 8u );
			ASSERT_EQ( first.variables.size(), 2u );
			ASSERT_EQ( second.variables.size(), 2u );
			EXPECT_EQ( first.variables[ 1 ].count, 2u );
			EXPECT_EQ( second.variables[ 1 ].name, "extra" );
			expect_span( text, first.registers[ 1 ].span, "%t" );
			const auto& inner = std::get<load>( first.instructions[ 0 ].operation );
			EXPECT_EQ( inner.destination.id, register_id{ 3 } );
			EXPECT_EQ( std::get<symbol_id>( inner.address.base ), symbol_id{ 1 } );
			EXPECT_EQ( inner.address.offset, 4 );
			const auto& outer = std::get<load>( first.instructions[ 1 ].operation );
			EXPECT_EQ( outer.destination.id, register_id{ 1 } );
			EXPECT_EQ( std::get<symbol_id>( outer.address.base ), symbol_id{ 0 } );
			ASSERT_TRUE( outer.address.element );
			EXPECT_EQ( outer.address.element->scale, 4u );
			const auto& next = std::get<load>( second.instructions[ 0 ].operation );
			EXPECT_EQ( next.destination.id, register_id{ 7 } );
			EXPECT_EQ( std::get<symbol_id>( next.address.base ), symbol_id{ 1 } );
			EXPECT_EQ( next.address.offset, 8 );
			const auto& moved
			    = std::get<move_value>( second.instructions[ 1 ].operation );
			EXPECT_EQ( moved.destination.id, register_id{ 6 } );
			EXPECT_EQ( std::get<register_id>( moved.source.value ), register_id{ 2 } );
		}

		TEST( Module, GatesLegacyThreadStorageAndRejectsDeviceFunctionSharing )
		{
			const std::string modern
			    = ".version 3.0\n.target sm_20\n.address_size 64\n";
			const std::string legacy
			    = ".version 2.3\n.target sm_20\n.address_size 64\n";
			const std::string kernel = ".visible .entry k() { ret; }";
			expect_error( modern + ".reg .b32 %r;" + kernel, ".reg",
			    "expected an entry, function, or variable declaration" );
			expect_error( modern + ".local .b32 x;" + kernel, ".local",
			    "module-scope .local variables are unsupported" );
			expect_error( legacy + ".reg .b32 %t<2>; .local .b32 %t1;" + kernel, "%t1",
			    "duplicate symbol '%t1'" );
			expect_error( legacy + ".local .b32 x; .global .u32 x;" + kernel, "x",
			    "duplicate symbol 'x'" );
			expect_error( legacy + ".reg .b32 %t<0>;" + kernel, "0",
			    "register bank size is out of range" );
			expect_error(
			    legacy + ".local .u32 x; .global .u64 p = generic(x);" + kernel, "x",
			    "only .global and .const variables can be used in initializers" );
			constexpr auto message
			    = "module-scope .local and .reg storage is unsupported with device "
			      "functions";
			expect_error( legacy + ".reg .u32 %r; .func f() { ret; }" + kernel, ".func",
			    message );
			expect_error( legacy + ".extern .func f(); .local .u32 x;" + kernel,
			    ".local", message );
		}

		TEST( Module, ParsesEveryScalarTypeWithoutAcceptingOtherSpellings )
		{
			for ( const auto& [ name, type ] : scalar_types )
			{
				SCOPED_TRACE( name );
				const auto parsed = parse_scalar_type( name );
				ASSERT_TRUE( parsed );
				EXPECT_EQ( *parsed, type );
			}
			for ( const auto name : { "", ".u32", "u", "u08", "u128", "b256", "f8",
			          "bf8", "f16x4", "bf16x3", "U32", "pred1", "u32x", "u32 " } )
			{
				EXPECT_FALSE( parse_scalar_type( name ) ) << name;
			}
		}

		TEST( Module, DeclaresScalarRegistersBanksAndNonPredicateParameters )
		{
			for ( const auto& [ name, type ] : scalar_types )
			{
				const auto declarations
				    = ".reg ." + std::string( name ) + " %v<2>, scalar; ret;";
				const auto parameters = type.kind == type_class::predicate
				    ? std::string{}
				    : ".param ." + std::string( name ) + " argument";
				const auto text = module_text( declarations, parameters );
				const auto parsed = parse_module( text );
				ASSERT_TRUE( parsed ) << parsed.error().message;
				const auto& entry = parsed->entries.front();
				ASSERT_EQ( entry.registers.size(), 3u );
				EXPECT_EQ( entry.registers[ 0 ].name, "%v0" );
				EXPECT_EQ( entry.registers[ 1 ].name, "%v1" );
				EXPECT_EQ( entry.registers[ 2 ].name, "scalar" );
				for ( const auto& declaration : entry.registers )
				{
					EXPECT_EQ( declaration.type, type );
				}
				expect_span( text, entry.registers[ 0 ].span, "%v" );
				expect_span( text, entry.registers[ 2 ].span, "scalar" );
				if ( type.kind != type_class::predicate )
				{
					ASSERT_EQ( entry.parameters.size(), 1u );
					EXPECT_EQ( entry.parameters[ 0 ].type, type );
					EXPECT_EQ( entry.parameters[ 0 ].name, "argument" );
					expect_span( text, entry.parameters[ 0 ].span, "argument" );
				}
			}
		}

		template <class Operation, class Kind>
		void expect_binary_forms( std::string_view name, Kind operation )
		{
			for ( const auto& [ suffix, type ] : scalar_types )
			{
				if ( std::is_same_v<Operation, binary>
				    && type.kind == type_class::floating_point )
				{
					continue;
				}
				const auto opcode
				    = std::string( name ) + "." + std::string( suffix );
				const auto text = instructions( opcode + " %r, %s, -1;" );
				const auto parsed = parse_module( text );
				ASSERT_TRUE( parsed ) << opcode << ": " << parsed.error().message;
				const auto& instruction
				    = parsed->entries.front().instructions.front();
				const auto& value = std::get<Operation>( instruction.operation );
				EXPECT_EQ( value.operation, operation );
				EXPECT_EQ( value.type, type );
				EXPECT_EQ( value.destination.id, register_id{ 1 } );
				EXPECT_EQ(
				    std::get<register_id>( value.left.value ), register_id{ 2 } );
				EXPECT_EQ(
				    std::get<immediate>( value.right.value ).value, UINT64_MAX );
				expect_span( text, instruction.opcode_span, opcode );
				expect_span( text, instruction.span, opcode + " %r, %s, -1;" );
				expect_span( text, value.destination.span, "%r" );
				expect_span( text, value.left.span, "%s" );
				expect_span( text, value.right.span, "-1" );
			}
		}

		TEST( Module, DecodesEveryBinaryOperationAndScalarTypeWithOperandSpans )
		{
			constexpr std::array operations{ std::pair{ "add", binary_operation::add },
			    std::pair{ "sub", binary_operation::subtract },
			    std::pair{ "mul.lo", binary_operation::multiply_low },
			    std::pair{ "mul.hi", binary_operation::multiply_high },
			    std::pair{ "mul.wide", binary_operation::multiply_wide },
			    std::pair{ "min", binary_operation::minimum },
			    std::pair{ "max", binary_operation::maximum } };
			for ( const auto& [ name, operation ] : operations )
			{
				expect_binary_forms<binary>( name, operation );
			}
			constexpr std::array logic_operations{
			    std::pair{ "and", logic_operation::bitwise_and },
			    std::pair{ "or", logic_operation::bitwise_or },
			    std::pair{ "xor", logic_operation::bitwise_xor },
			    std::pair{ "shl", logic_operation::shift_left },
			    std::pair{ "shr", logic_operation::shift_right } };
			for ( const auto& [ name, operation ] : logic_operations )
			{
				expect_binary_forms<logic_binary>( name, operation );
			}
			for ( const auto opcode : { "shl.b32", "shr.s64" } )
			{
				const auto text
				    = instructions( std::string( opcode ) + " %rd, -1, %r;" );
				const auto parsed = parse_module( text );
				ASSERT_TRUE( parsed ) << parsed.error().message;
				const auto& value = std::get<logic_binary>(
				    parsed->entries[ 0 ].instructions[ 0 ].operation );
				EXPECT_EQ(
				    std::get<register_id>( value.right.value ), register_id{ 1 } );
				expect_span( text, value.right.span, "%r" );
			}
		}

		TEST( Module, DecodesUnaryOperationsAndMultiplyAddModes )
		{
			constexpr std::array unary_operations{
			    std::pair{ "neg", unary_operation::negate },
			    std::pair{ "abs", unary_operation::absolute } };
			constexpr std::array modes{ std::pair{ "lo", multiply_add_mode::low },
			    std::pair{ "hi", multiply_add_mode::high },
			    std::pair{ "wide", multiply_add_mode::wide } };
			for ( const auto& [ suffix, type ] : scalar_types )
			{
				for ( const auto& [ name, operation ] : unary_operations )
				{
					if ( type.kind == type_class::floating_point )
					{
						continue;
					}
					const auto opcode
					    = std::string( name ) + "." + std::string( suffix );
					const auto text = instructions( opcode + " %r, -2;" );
					const auto parsed = parse_module( text );
					ASSERT_TRUE( parsed ) << parsed.error().message;
					const auto& value = std::get<unary>(
					    parsed->entries[ 0 ].instructions[ 0 ].operation );
					EXPECT_EQ( value.operation, operation );
					EXPECT_EQ( value.type, type );
					EXPECT_EQ( value.destination.id, register_id{ 1 } );
					EXPECT_EQ( std::get<immediate>( value.source.value ).value,
					    UINT64_MAX - 1 );
					expect_span( text, value.destination.span, "%r" );
					expect_span( text, value.source.span, "-2" );
				}
				for ( const auto& [ name, mode ] : modes )
				{
					const auto opcode = "mad." + std::string( name ) + "."
					    + std::string( suffix );
					const auto text
					    = instructions( opcode + " %rd, %r, 0x2, %sd;" );
					const auto parsed = parse_module( text );
					ASSERT_TRUE( parsed ) << parsed.error().message;
					const auto& value = std::get<multiply_add>(
					    parsed->entries[ 0 ].instructions[ 0 ].operation );
					EXPECT_EQ( value.mode, mode );
					EXPECT_EQ( value.type, type );
					EXPECT_EQ( value.destination.id, register_id{ 3 } );
					EXPECT_EQ( std::get<register_id>( value.left.value ),
					    register_id{ 1 } );
					EXPECT_EQ(
					    std::get<immediate>( value.right.value ).value, 2u );
					EXPECT_EQ( std::get<register_id>( value.addend.value ),
					    register_id{ 4 } );
					expect_span( text, value.destination.span, "%rd" );
					expect_span( text, value.left.span, "%r" );
					expect_span( text, value.right.span, "0x2" );
					expect_span( text, value.addend.span, "%sd" );
				}
				const auto opcode = "not." + std::string( suffix );
				const auto text = instructions( opcode + " %r, -2;" );
				const auto parsed = parse_module( text );
				ASSERT_TRUE( parsed ) << parsed.error().message;
				const auto& inverted = std::get<logic_not>(
				    parsed->entries[ 0 ].instructions[ 0 ].operation );
				EXPECT_EQ( inverted.type, type );
				EXPECT_EQ( inverted.destination.id, register_id{ 1 } );
				EXPECT_EQ( std::get<immediate>( inverted.source.value ).value,
				    UINT64_MAX - 1 );
				expect_span( text, inverted.destination.span, "%r" );
				expect_span( text, inverted.source.span, "-2" );
			}
		}

		TEST( Module, DecodesEveryComparisonRelationAndSelection )
		{
			constexpr std::array relations{ std::pair{ "eq", comparison::eq },
			    std::pair{ "ne", comparison::ne }, std::pair{ "lt", comparison::lt },
			    std::pair{ "le", comparison::le }, std::pair{ "gt", comparison::gt },
			    std::pair{ "ge", comparison::ge }, std::pair{ "lo", comparison::lo },
			    std::pair{ "ls", comparison::ls }, std::pair{ "hi", comparison::hi },
			    std::pair{ "hs", comparison::hs } };
			for ( const auto& [ suffix, type ] : scalar_types )
			{
				for ( const auto& [ name, relation ] : relations )
				{
					const auto text
					    = instructions( "setp." + std::string( name ) + "."
					        + std::string( suffix ) + " %p, %r, 7;" );
					const auto parsed = parse_module( text );
					ASSERT_TRUE( parsed ) << parsed.error().message;
					const auto& value = std::get<compare>(
					    parsed->entries[ 0 ].instructions[ 0 ].operation );
					EXPECT_EQ( value.relation, relation );
					EXPECT_EQ( value.type, type );
					EXPECT_EQ( value.destination.id, register_id{ 0 } );
					EXPECT_EQ( std::get<register_id>( value.left.value ),
					    register_id{ 1 } );
					EXPECT_EQ(
					    std::get<immediate>( value.right.value ).value, 7u );
					expect_span( text, value.destination.span, "%p" );
					expect_span( text, value.left.span, "%r" );
					expect_span( text, value.right.span, "7" );
				}
				const auto text = instructions(
				    "selp." + std::string( suffix ) + " %r, %s, -3, %p;" );
				const auto parsed = parse_module( text );
				ASSERT_TRUE( parsed ) << parsed.error().message;
				const auto& value = std::get<select>(
				    parsed->entries[ 0 ].instructions[ 0 ].operation );
				EXPECT_EQ( value.type, type );
				EXPECT_EQ( value.destination.id, register_id{ 1 } );
				EXPECT_EQ( std::get<register_id>( value.when_true.value ),
				    register_id{ 2 } );
				EXPECT_EQ( std::get<immediate>( value.when_false.value ).value,
				    UINT64_MAX - 2 );
				EXPECT_EQ( value.condition.id, register_id{ 0 } );
				expect_span( text, value.destination.span, "%r" );
				expect_span( text, value.when_true.span, "%s" );
				expect_span( text, value.when_false.span, "-3" );
				expect_span( text, value.condition.span, "%p" );
			}
			expect_error( instructions( "selp.u32 %r, %s, 0, 1;" ), "1",
			    "expected a symbol name" );
		}

		TEST( Module, DecodesValueMovesAndAllSpecialRegistersAndComponents )
		{
			for ( const auto& [ suffix, type ] : scalar_types )
			{
				const auto opcode = "mov." + std::string( suffix );
				const auto text
				    = instructions( opcode + " %r, %s; " + opcode + " %r, -1;" );
				const auto parsed = parse_module( text );
				ASSERT_TRUE( parsed ) << parsed.error().message;
				const auto& values = parsed->entries[ 0 ].instructions;
				const auto& moved = std::get<move_value>( values[ 0 ].operation );
				const auto& literal = std::get<move_value>( values[ 1 ].operation );
				EXPECT_EQ( moved.type, type );
				EXPECT_EQ( literal.type, type );
				EXPECT_EQ( moved.destination.id, register_id{ 1 } );
				EXPECT_EQ(
				    std::get<register_id>( moved.source.value ), register_id{ 2 } );
				EXPECT_EQ(
				    std::get<immediate>( literal.source.value ).value, UINT64_MAX );
				expect_span( text, moved.destination.span, "%r" );
				expect_span( text, moved.source.span, "%s" );
				expect_span( text, literal.source.span, "-1" );
			}
			constexpr std::array kinds{ std::pair{ "%tid", special_register_kind::tid },
			    std::pair{ "%ntid", special_register_kind::ntid },
			    std::pair{ "%ctaid", special_register_kind::ctaid },
			    std::pair{ "%nctaid", special_register_kind::nctaid } };
			constexpr std::array components{
			    std::pair{ "x", special_register_component::x },
			    std::pair{ "y", special_register_component::y },
			    std::pair{ "z", special_register_component::z },
			    std::pair{ "w", special_register_component::w } };
			for ( const auto type : { "u32", "b32", "s32" } )
			{
				for ( const auto& [ name, kind ] : kinds )
				{
					for ( const auto& [ suffix, component ] : components )
					{
						const auto special
						    = std::string( name ) + "." + suffix;
						const auto text
						    = instructions( "mov." + std::string( type )
						        + " %r, " + special + ";" );
						const auto parsed = parse_module( text );
						ASSERT_TRUE( parsed ) << parsed.error().message;
						const auto& value = std::get<move_special_register>(
						    parsed->entries[ 0 ]
						        .instructions[ 0 ]
						        .operation );
						EXPECT_EQ( value.type, *parse_scalar_type( type ) );
						EXPECT_EQ( value.destination.id, register_id{ 1 } );
						EXPECT_EQ( value.source.kind, kind );
						EXPECT_EQ( value.source.component, component );
						expect_span( text, value.destination.span, "%r" );
						expect_span( text, value.source.span, special );
					}
				}
			}
			for ( const auto special : { "%tid", "%ntid.q", "%ctaid.xx", "%nctaid.v" } )
			{
				expect_error(
				    instructions( "mov.u32 %r, " + std::string( special ) + ";" ),
				    special,
				    "expected %tid, %ntid, %ctaid or %nctaid with .x, .y, .z or "
				    ".w" );
			}
			expect_error( instructions( "add.u32 %r, %tid.x, 1;" ), "%tid.x",
			    "expected a symbol name" );
		}

		TEST( Module, DecodesConversionsAndBothAddressConversionDirections )
		{
			for ( const auto& destination : scalar_types )
			{
				for ( const auto& source : scalar_types )
				{
					const auto opcode = "cvt." + std::string( destination.name )
					    + "." + std::string( source.name );
					const auto text = instructions( opcode + " %rd, %s;" );
					const auto parsed = parse_module( text );
					ASSERT_TRUE( parsed ) << parsed.error().message;
					std::visit(
					    [ & ]( const auto& value )
					    {
						    using decoded = std::decay_t<decltype( value )>;
						    if constexpr ( std::is_same_v<decoded, convert>
						        || std::is_same_v<decoded, float_convert> )
						    {
							    const bool floating
							        = destination.type.kind
							            == type_class::floating_point
							        || source.type.kind
							            == type_class::floating_point;
							    EXPECT_EQ( (std::is_same_v<decoded,
							                   float_convert>),
							        floating );
							    EXPECT_EQ( value.destination_type,
							        destination.type );
							    EXPECT_EQ(
							        value.source_type, source.type );
							    EXPECT_EQ( value.destination.id,
							        register_id{ 3 } );
							    EXPECT_EQ( std::get<register_id>(
							                   value.source.value ),
							        register_id{ 2 } );
							    expect_span( text,
							        value.destination.span, "%rd" );
							    expect_span(
							        text, value.source.span, "%s" );
						    }
						    else
						    {
							    ADD_FAILURE()
							        << "expected a conversion";
						    }
					    },
					    parsed->entries[ 0 ].instructions[ 0 ].operation );
				}
			}
			for ( const bool to_generic : { false, true } )
			{
				const auto opcode
				    = to_generic ? "cvta.global.u64" : "cvta.to.global.u64";
				const auto text
				    = instructions( std::string( opcode ) + " %sd, %rd;" );
				const auto parsed = parse_module( text );
				ASSERT_TRUE( parsed ) << parsed.error().message;
				const auto& value = std::get<convert_address>(
				    parsed->entries[ 0 ].instructions[ 0 ].operation );
				EXPECT_EQ( value.space, memory_space::global );
				EXPECT_EQ( value.to_generic, to_generic );
				EXPECT_EQ( value.type,
				    ( scalar_type{ type_class::unsigned_integer, 64 } ) );
				EXPECT_EQ( value.destination.id, register_id{ 4 } );
				EXPECT_EQ(
				    std::get<register_id>( value.source.value ), register_id{ 3 } );
				expect_span( text, value.destination.span, "%sd" );
				expect_span( text, value.source.span, "%rd" );
			}
		}

		TEST( Module, DecodesTypedMemorySpacesAndNonCoherentLoads )
		{
			for ( const auto& [ suffix, type ] : scalar_types )
			{
				for ( const auto space : { "param", "global", "global.nc" } )
				{
					const bool parameter = std::string_view( space ) == "param";
					const auto base = parameter ? "ptr" : "%sd";
					const auto opcode = "ld." + std::string( space ) + "."
					    + std::string( suffix );
					const auto text
					    = instructions( opcode + " %r, [" + base + "];" );
					const auto parsed = parse_module( text );
					ASSERT_TRUE( parsed ) << parsed.error().message;
					const auto& value = std::get<load>(
					    parsed->entries[ 0 ].instructions[ 0 ].operation );
					EXPECT_EQ( value.space,
					    parameter ? memory_space::param
					              : memory_space::global );
					EXPECT_EQ( value.access == load_access::non_coherent,
					    std::string_view( space ) == "global.nc" );
					EXPECT_EQ( value.type, type );
					EXPECT_EQ( value.destination.id, register_id{ 1 } );
					if ( parameter )
					{
						EXPECT_EQ(
						    std::get<parameter_id>( value.address.base ),
						    parameter_id{ 1 } );
					}
					else
					{
						EXPECT_EQ(
						    std::get<register_id>( value.address.base ),
						    register_id{ 4 } );
					}
					EXPECT_EQ( value.address.offset, 0 );
					expect_span( text, value.destination.span, "%r" );
					expect_span( text, value.address.base_span, base );
					expect_span( text, value.address.span,
					    "[" + std::string( base ) + "]" );
				}
				const auto text = instructions(
				    "st.global." + std::string( suffix ) + " [%rd], -1;" );
				const auto parsed = parse_module( text );
				ASSERT_TRUE( parsed ) << parsed.error().message;
				const auto& value = std::get<store>(
				    parsed->entries[ 0 ].instructions[ 0 ].operation );
				EXPECT_EQ( value.space, memory_space::global );
				EXPECT_EQ( value.type, type );
				EXPECT_EQ(
				    std::get<register_id>( value.address.base ), register_id{ 3 } );
				EXPECT_EQ(
				    std::get<immediate>( value.source.value ).value, UINT64_MAX );
				expect_span( text, value.address.base_span, "%rd" );
				expect_span( text, value.address.span, "[%rd]" );
				expect_span( text, value.source.span, "-1" );
			}
		}

		TEST( Module, PreservesSignedAddressOffsetsAndTheirWholeAddressSpans )
		{
			constexpr std::array offsets{ std::pair{ "+4", 4LL },
			    std::pair{ "-4", -4LL }, std::pair{ "+-4", -4LL },
			    std::pair{ "+ 0x10U", 16LL }, std::pair{ "+0", 0LL },
			    std::pair{ "-0", 0LL }, std::pair{ "+2147483647", 2147483647LL },
			    std::pair{ "-2147483648", -2147483648LL },
			    std::pair{ "+-0x80000000", -2147483648LL },
			    std::pair{ "+(1<<31)-1", 2147483647LL },
			    std::pair{ "+-(1<<31)", -2147483648LL },
			    std::pair{ "+WARP_SZ/2-4", 12LL }, std::pair{ "+~0", -1LL } };
			for ( const auto& [ spelling, offset ] : offsets )
			{
				const auto global = "[%rd" + std::string( spelling ) + "]";
				const auto parameter = "[ptr" + std::string( spelling ) + "]";
				const auto text = instructions( "ld.global.u32 %r, " + global
				    + "; st.global.u32 " + global + ", %r; ld.param.u16 %s, "
				    + parameter + ";" );
				const auto parsed = parse_module( text );
				ASSERT_TRUE( parsed ) << parsed.error().message;
				const auto& values = parsed->entries[ 0 ].instructions;
				const auto& loaded
				    = std::get<load>( values[ 0 ].operation ).address;
				const auto& stored
				    = std::get<store>( values[ 1 ].operation ).address;
				const auto& param = std::get<load>( values[ 2 ].operation ).address;
				EXPECT_EQ( loaded.offset, offset );
				EXPECT_EQ( stored.offset, offset );
				EXPECT_EQ( param.offset, offset );
				EXPECT_EQ( std::get<register_id>( loaded.base ), register_id{ 3 } );
				EXPECT_EQ(
				    std::get<parameter_id>( param.base ), parameter_id{ 1 } );
				expect_span( text, loaded.span, global );
				expect_span( text, stored.span, global );
				expect_span( text, param.span, parameter );
				expect_span( text, loaded.base_span, "%rd" );
				expect_span( text, param.base_span, "ptr" );
			}
			for ( const auto offset :
			    { "+2147483648", "-2147483649", "+-2147483649", "+0xffffffff",
			        "-18446744073709551615", "+(1<<31)", "+-(1<<31)-1" } )
			{
				expect_error( instructions( "ld.global.u32 %r, [%rd"
				                  + std::string( offset ) + "];" ),
				    offset, "address offset exceeds 32 bits" );
				expect_error( instructions( "ld.param.u32 %r, [ptr"
				                  + std::string( offset ) + "];" ),
				    offset, "address offset exceeds 32 bits" );
			}
			expect_error(
			    instructions( "ld.global.u32 %r, [%rd+18446744073709551616];" ),
			    "18446744073709551616", "integer literal exceeds 64 bits" );
			for ( const auto address : { "[123]", "[-1]", "[+0x10]", "[(2<<3)]" } )
			{
				expect_error( instructions( "ld.global.u32 %r, "
				                  + std::string( address ) + ";" ),
				    address,
				    "absolute addresses are unsupported: ptxas accepts them only "
				    "in .local, "
				    "whose layout it owns" );
			}
			expect_error( instructions( "ld.global.u32 %r, [%rd+%s];" ), "%s",
			    "expected an integer literal" );
			expect_error( instructions( "ld.global.u32 %r, [%rd--1];" ), "-",
			    "expected an integer literal" );
		}

		TEST( Module, LocatesUnsupportedModifiersUnknownTypesAndMissingModifiers )
		{
			struct example
			{
				std::string_view opcode;
				std::string_view offending;
				std::string_view message;
			};
			constexpr std::array examples{
			    example{ "suld.p.1d.b32.trap", ".p", "unsupported modifier '.p'" },
			    example{
			        "sured.b.add.a1d.u32.trap", ".a1d", "unsupported modifier '.a1d'" },
			    example{ "add.rn.s32", ".rn", "unsupported modifier '.rn'" },
			    example{ "mul.lo.cc.u32", ".cc", "unsupported modifier '.cc'" },
			    example{ "add.u32.cc", ".cc", "unsupported modifier '.cc'" },
			    example{ "mul.hi.sat.s32", ".sat", "unsupported modifier '.sat'" },
			    example{ "mad.wide.cc.u32", ".cc", "unsupported modifier '.cc'" },
			    example{ "ld.shared.mmio.relaxed.sys.u32", ".mmio",
			        "unsupported modifier '.mmio'" },
			    example{ "ld.global.v16.u32", ".v16", "unsupported modifier '.v16'" },
			    example{
			        "ld.global.volatile.ca.u32", ".ca", "unsupported modifier '.ca'" },
			    example{ "ld.param.nc.u32", ".nc", "unsupported modifier '.nc'" },
			    example{ "st.global.nc.u32", ".nc", "unsupported modifier '.nc'" },
			    example{ "st.const.u32", ".const", "unsupported modifier '.const'" },
			    example{ "cvt.rn.u64.u32", ".rn", "unsupported modifier '.rn'" },
			    example{ "cvt.u64.rn.u32", ".rn", "unsupported modifier '.rn'" },
			    example{ "setp.eq.and.sat.u32", ".sat", "unsupported modifier '.sat'" },
			    example{ "setp.nan.rn.f32", ".rn", "unsupported modifier '.rn'" },
			    example{ "add.b256", ".b256", "unknown type '.b256'" },
			    example{ "ld.global.u128", ".u128", "unknown type '.u128'" },
			    example{ "cvt.u32.bf8", ".bf8", "unknown type '.bf8'" },
			    example{ "mov.f16x4", ".f16x4", "unknown type '.f16x4'" },
			    example{ "add", "add", "expected type in 'add'" },
			    example{ "mul.u32", "mul.u32", "expected multiply mode in 'mul.u32'" },
			    example{ "mad", "mad", "expected multiply mode in 'mad'" },
			    example{ "mul.wide", "mul.wide", "expected type in 'mul.wide'" },
			    example{ "setp.u32", "setp.u32", "expected comparison in 'setp.u32'" },
			    example{ "setp.eq", "setp.eq", "expected type in 'setp.eq'" },
			    example{ "ld.shared.nc.u32", ".nc", "unsupported modifier '.nc'" },
			    example{ "ld.global", "ld.global", "expected type in 'ld.global'" },
			    example{ "ld.relaxed.cta.local.u32", ".relaxed",
			        "unsupported modifier '.relaxed'" },
			    example{ "cvt", "cvt", "expected destination type in 'cvt'" },
			    example{ "cvt.u64", "cvt.u64", "expected source type in 'cvt.u64'" },
			    example{ "cvta.to.u64", "cvta.to.u64",
			        "expected memory space in 'cvta.to.u64'" },
			    example{ "mov.u32.extra", ".extra", "unsupported modifier '.extra'" } };
			for ( const auto& item : examples )
			{
				SCOPED_TRACE( item.opcode );
				expect_error( instructions( std::string( item.opcode ) + ";" ),
				    item.offending, item.message );
			}
		}

		TEST( Module, PreservesGuardsOnEveryFamilyWithoutLegalityChecks )
		{
			for ( const auto body :
			    { "ld.param.u64 %r, [n];", "st.global.u32 [%rd], %p;",
			        "mov.u32 %rd, %p;", "mov.b64 %r, %nctaid.z;", "add.f32 %p, %rd, 1;",
			        "neg.u32 %s, %r;", "mad.wide.u64 %r, 1, 2, 3;",
			        "setp.lo.s32 %r, 1, 2;", "selp.pred %p, %r, %s, %rd;",
			        "cvt.f32.u8 %p, 4;", "cvta.global.u32 %r, %s;", "bra done;",
			        "ret;" } )
			{
				for ( const auto guard : { "@%r ", "@!%p " } )
				{
					const auto statement = std::string( guard ) + body;
					const auto text = instructions( statement + " done: ret;" );
					const auto parsed = parse_module( text );
					ASSERT_TRUE( parsed ) << parsed.error().message;
					const auto& value = parsed->entries[ 0 ].instructions[ 0 ];
					ASSERT_TRUE( value.guard );
					const bool negated
					    = std::string_view( guard ).contains( '!' );
					EXPECT_EQ( value.guard->negated, negated );
					EXPECT_EQ( value.guard->predicate.id,
					    register_id{ negated ? 0u : 1u } );
					expect_span( text, value.guard->predicate.span,
					    negated ? "%p" : "%r" );
					expect_span( text, value.span, statement );
					EXPECT_EQ( value.opcode_span.offset,
					    value.span.offset + std::string_view( guard ).size() );
				}
			}
		}

		TEST( Module, FoldsIntegerConstantsAndPreservesTheirSourceSpans )
		{
			struct example
			{
				std::string_view spelling;
				std::uint64_t value;
			};
			constexpr std::array examples{ example{ "0", 0 }, example{ "0U", 0 },
			    example{ "+0", 0 }, example{ "-0", 0 }, example{ "42", 42 },
			    example{ "42U", 42 }, example{ "+ 42U", 42 }, example{ "0x2a", 42 },
			    example{ "+0X2AU", 42 }, example{ "-0x2aU", 0xffffffffffffffd6ULL },
			    example{ "4294967296U", 0x100000000ULL },
			    example{ "-2147483648", 0xffffffff80000000ULL },
			    example{ "9223372036854775808", 0x8000000000000000ULL },
			    example{ "-9223372036854775808", 0x8000000000000000ULL },
			    example{ "18446744073709551615U", UINT64_MAX },
			    example{ "0XFFFFFFFFFFFFFFFF", UINT64_MAX },
			    example{ "-18446744073709551615U", 1 }, example{ "-1", UINT64_MAX },
			    example{ "00", 0 }, example{ "077U", 63 }, example{ "0b11", 3 },
			    example{ "0B1010U", 10 }, example{ "--1", 1 },
			    example{ "0xffffffffffffffff + 2", 1 },
			    example{ "(0x7fffffffffffffff+1) / 2", 0xc000000000000000ULL },
			    example{ "(1 << 63) * 2", 0 }, example{ "WARP_SZ - 3*4-2", 18 },
			    example{ "15/*x*/ / 3/2", 2 }, example{ "-7 / 3", UINT64_MAX - 1 },
			    example{ "(.u64)-1/2", INT64_MAX }, example{ "-1/2U", INT64_MAX },
			    example{ "(.s64)~0/2", 0 }, example{ "-7 % 3", 0 },
			    example{ "(-2 % -1) >> 63", 1 }, example{ "-1 >> 1U", UINT64_MAX },
			    example{ "-1U >> 1", INT64_MAX }, example{ "1 << 65", 2 },
			    example{ "1 << -1", 1ULL << 63 }, example{ "-2 >> 64", UINT64_MAX - 1 },
			    example{ "1 + 2 << 2 + 1", 24 }, example{ "~0 >> 63", 1 },
			    example{ "(0U-1) >> 63", 1 }, example{ "0x8000000000000000>>63", 1 },
			    example{ "(-1|0)>>63", UINT64_MAX }, example{ "(-1&-1U)>>63", 1 },
			    example{ "1 | 2 ^ 6 & 3", 1 }, example{ "-1 < 0U", 0 },
			    example{ "1 < 2 == 3 > 2", 1 }, example{ "1 != 2 && 3 >= 4", 0 },
			    example{ "!0 || 1 && 0", 1 }, example{ "(!1U-1) <= 0", 1 },
			    example{ "0 ? 5 : 1 ? 3 : 4", 3 }, example{ "1 ? 0 ? 5 : 7 : 4", 7 },
			    example{ "(1 ? -1 : 0U) < 0", 1 }, example{ "(0 ? 1U : -1) < 0", 1 } };
			for ( const auto& [ spelling, expected ] : examples )
			{
				const auto literal = std::string( spelling );
				const auto text = instructions( "add.u32 %r, " + literal
				    + ", 0; shl.b64 %rd, %rd, " + literal + "; cvt.u64.u32 %sd, "
				    + literal + ";" );
				const auto parsed = parse_module( text );
				ASSERT_TRUE( parsed ) << parsed.error().message;
				const auto& values = parsed->entries[ 0 ].instructions;
				for ( const auto* value :
				    { &std::get<binary>( values[ 0 ].operation ).left,
				        &std::get<logic_binary>( values[ 1 ].operation ).right,
				        &std::get<convert>( values[ 2 ].operation ).source } )
				{
					EXPECT_EQ(
					    std::get<immediate>( value->value ).value, expected );
					expect_span( text, value->span, spelling );
				}
			}
			for ( const auto value : { "18446744073709551616", "0x10000000000000000",
			          "02000000000000000000000U",
			          "0B10000000000000000000000000000000000000000000000000000000000000"
			          "000" } )
			{
				expect_error(
				    instructions( "add.u32 %r, %s, " + std::string( value ) + ";" ),
				    value, "integer literal exceeds 64 bits" );
			}
		}

		TEST( Module, ParsesOwnedVectorAddFixtureWithTypedOperands )
		{
			const auto path
			    = std::filesystem::path( KERNELDEC_FIXTURE_DIR ) / "vector_add_u32.ptx";
			std::ifstream input( path, std::ios::binary );
			ASSERT_TRUE( input );
			std::string text( ( std::istreambuf_iterator<char>( input ) ),
			    std::istreambuf_iterator<char>() );
			auto parsed = parse_module( text );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			ASSERT_EQ( parsed->entries.size(), 1u );
			const auto& entry = parsed->entries.front();
			EXPECT_EQ( entry.name, "vector_add_u32" );
			expect_span( text, entry.name_span, entry.name );
			ASSERT_EQ( entry.parameters.size(), 4u );
			EXPECT_EQ( entry.parameters[ 0 ].type,
			    ( scalar_type{ type_class::unsigned_integer, 64 } ) );
			EXPECT_EQ( entry.parameters[ 3 ].type,
			    ( scalar_type{ type_class::unsigned_integer, 32 } ) );
			ASSERT_EQ( entry.registers.size(), 24u );
			EXPECT_EQ( entry.registers[ 0 ].name, "%p0" );
			EXPECT_EQ( entry.registers[ 2 ].name, "%r0" );
			EXPECT_EQ( entry.registers[ 9 ].name, "%rd0" );
			EXPECT_EQ( entry.registers[ 23 ].name, "%rd14" );
			ASSERT_EQ( entry.instructions.size(), 24u );
			for ( std::uint32_t index = 0; index < 3; ++index )
			{
				const auto& parameter
				    = std::get<load>( entry.instructions[ index ].operation );
				EXPECT_EQ( parameter.space, memory_space::param );
				EXPECT_EQ( std::get<parameter_id>( parameter.address.base ),
				    parameter_id{ index } );
				EXPECT_EQ( parameter.destination.id, register_id{ 11 + index } );
				EXPECT_EQ( parameter.type,
				    ( scalar_type{ type_class::unsigned_integer, 64 } ) );
			}
			EXPECT_EQ(
			    std::get<move_special_register>( entry.instructions[ 4 ].operation )
			        .source.kind,
			    special_register_kind::ctaid );
			EXPECT_EQ(
			    std::get<move_special_register>( entry.instructions[ 5 ].operation )
			        .source.kind,
			    special_register_kind::ntid );
			EXPECT_EQ(
			    std::get<move_special_register>( entry.instructions[ 7 ].operation )
			        .source.kind,
			    special_register_kind::tid );
			EXPECT_EQ(
			    std::get<convert>( entry.instructions[ 8 ].operation ).destination.id,
			    register_id{ 16 } );
			for ( const auto index : { 9u, 14u, 16u, 21u } )
			{
				const auto& value
				    = std::get<binary>( entry.instructions[ index ].operation );
				EXPECT_EQ( value.operation, binary_operation::add );
				EXPECT_EQ(
				    value.type, ( scalar_type{ type_class::signed_integer, 64 } ) );
			}
			for ( const auto index : { 12u, 15u, 20u } )
			{
				EXPECT_FALSE( std::get<convert_address>(
				    entry.instructions[ index ].operation )
				        .to_generic );
			}
			EXPECT_EQ(
			    std::get<register_id>(
			        std::get<load>( entry.instructions[ 17 ].operation ).address.base ),
			    register_id{ 21 } );
			EXPECT_EQ(
			    std::get<register_id>(
			        std::get<load>( entry.instructions[ 18 ].operation ).address.base ),
			    register_id{ 19 } );
			const auto& loaded = std::get<load>( entry.instructions[ 3 ].operation );
			EXPECT_EQ(
			    loaded.type, ( scalar_type{ type_class::unsigned_integer, 32 } ) );
			EXPECT_EQ( loaded.destination.id, register_id{ 14 } );
			EXPECT_EQ(
			    std::get<parameter_id>( loaded.address.base ), parameter_id{ 3 } );
			expect_span( text, loaded.destination.span, "%rd5" );
			expect_span( text, loaded.address.base_span, "vector_add_u32_param_3" );
			const auto& product = std::get<binary>( entry.instructions[ 6 ].operation );
			EXPECT_EQ( product.operation, binary_operation::multiply_wide );
			EXPECT_EQ( product.destination.id, register_id{ 15 } );
			EXPECT_EQ( std::get<register_id>( product.left.value ), register_id{ 3 } );
			EXPECT_EQ( std::get<register_id>( product.right.value ), register_id{ 4 } );
			const auto& compared
			    = std::get<compare>( entry.instructions[ 10 ].operation );
			EXPECT_EQ( compared.relation, comparison::ge );
			EXPECT_EQ( compared.destination.id, register_id{ 1 } );
			const auto& guarded = entry.instructions[ 11 ];
			ASSERT_TRUE( guarded.guard );
			EXPECT_FALSE( guarded.guard->negated );
			EXPECT_EQ( guarded.guard->predicate.id, register_id{ 1 } );
			EXPECT_EQ( std::get<branch>( guarded.operation ).target.id, label_id{ 0 } );
			ASSERT_EQ( entry.labels.size(), 1u );
			EXPECT_EQ( entry.labels.front().instruction_index, 23u );
			EXPECT_EQ( std::get<immediate>(
			               std::get<logic_binary>( entry.instructions[ 13 ].operation )
			                   .right.value )
			               .value,
			    2u );
			const auto& stored = std::get<store>( entry.instructions[ 22 ].operation );
			EXPECT_EQ(
			    std::get<register_id>( stored.address.base ), register_id{ 23 } );
			EXPECT_EQ( std::get<register_id>( stored.source.value ), register_id{ 8 } );
			EXPECT_TRUE( std::holds_alternative<return_instruction>(
			    entry.instructions.back().operation ) );
			text.assign( text.size(), '?' );
			EXPECT_EQ( entry.name, "vector_add_u32" );
			EXPECT_EQ( entry.parameters[ 3 ].name, "vector_add_u32_param_3" );
			EXPECT_EQ( entry.registers.back().name, "%rd14" );
			EXPECT_EQ( entry.labels.front().name, "$L__BB0_2" );
			EXPECT_EQ( parsed->header.target, "sm_80" );
		}

		TEST( Module, AssignsCompactIdsAndResolvesForwardLabels )
		{
			const auto text = module_text(
			    ".reg .b64 %wide; .reg .b32 %r<3>, scalar; .reg .pred %p<2>;\n"
			    "bra last; first: @!%p1 bra first; @%p0 bra last; last: ret;" );
			const auto parsed = parse_module( text );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			const auto& entry = parsed->entries.front();
			ASSERT_EQ( entry.registers.size(), 7u );
			EXPECT_EQ( entry.registers[ 0 ].name, "%wide" );
			EXPECT_EQ( entry.registers[ 1 ].name, "%r0" );
			EXPECT_EQ( entry.registers[ 3 ].name, "%r2" );
			EXPECT_EQ( entry.registers[ 4 ].name, "scalar" );
			EXPECT_EQ( entry.registers[ 6 ].name, "%p1" );
			ASSERT_EQ( entry.labels.size(), 2u );
			EXPECT_EQ( entry.labels[ 0 ].name, "first" );
			EXPECT_EQ( entry.labels[ 0 ].instruction_index, 1u );
			EXPECT_EQ( entry.labels[ 1 ].name, "last" );
			EXPECT_EQ( entry.labels[ 1 ].instruction_index, 3u );
			EXPECT_EQ( std::get<branch>( entry.instructions[ 0 ].operation ).target.id,
			    label_id{ 1 } );
			EXPECT_EQ( std::get<branch>( entry.instructions[ 1 ].operation ).target.id,
			    label_id{ 0 } );
			ASSERT_TRUE( entry.instructions[ 1 ].guard );
			EXPECT_TRUE( entry.instructions[ 1 ].guard->negated );
			EXPECT_EQ( entry.instructions[ 1 ].guard->predicate.id, register_id{ 6 } );
			expect_span( text, entry.instructions[ 1 ].span, "@!%p1 bra first;" );
			expect_span( text, entry.instructions[ 1 ].opcode_span, "bra" );
			expect_span( text,
			    std::get<branch>( entry.instructions[ 0 ].operation ).target.span,
			    "last" );
		}

		TEST( Module, KeepsMultipleEntriesAndTheirSymbolsIndependent )
		{
			const auto text
			    = module_text( ".reg .b32 %r; ld.param.u32 %r, [n]; done: ret;",
			          ".param .u32 n" )
			    + "\n.visible .entry second(.param .u64 n) { .reg .b64 %r; bra done; "
			      "ld.param.u64 %r, [n]; done: ret; }";
			const auto parsed = parse_module( text );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			ASSERT_EQ( parsed->entries.size(), 2u );
			EXPECT_EQ( parsed->entries[ 0 ].parameters[ 0 ].type,
			    ( scalar_type{ type_class::unsigned_integer, 32 } ) );
			const auto& second = parsed->entries[ 1 ];
			EXPECT_EQ( second.parameters[ 0 ].type,
			    ( scalar_type{ type_class::unsigned_integer, 64 } ) );
			EXPECT_EQ(
			    second.registers[ 0 ].type, ( scalar_type{ type_class::bit, 64 } ) );
			EXPECT_EQ(
			    std::get<parameter_id>(
			        std::get<load>( second.instructions[ 1 ].operation ).address.base ),
			    parameter_id{ 0 } );
			EXPECT_EQ( parsed->entries[ 0 ].labels[ 0 ].instruction_index, 1u );
			EXPECT_EQ( second.labels[ 0 ].instruction_index, 2u );
			expect_error( module_text( ".reg .b32 %r; ret;" )
			        + " .visible .entry second() { add.u32 %r, 1, 2; }",
			    "%r", "undefined symbol '%r'" );
			expect_error(
			    module_text( "done: ret;" ) + " .visible .entry second() { bra done; }",
			    "done", "undefined symbol 'done'" );
			expect_error( module_text( "ret;" )
			        + " .visible .entry second() { .reg .b32 %r; ld.param.u32 %r, [n]; "
			          "}",
			    "n", "undefined symbol 'n'" );
		}

		TEST( Module, RejectsDuplicateUndefinedAndWrongKindSymbols )
		{
			expect_error( module_text( "ret;", ".param .u32 n, .param .u64 n" ), "n",
			    "duplicate symbol 'n'" );
			expect_error( module_text( ".reg .b32 %r; .reg .b64 %r; ret;" ), "%r",
			    "duplicate symbol '%r'" );
			expect_error( module_text( ".reg .b32 %r<2>; .reg .b32 %r1;" ), "%r1",
			    "duplicate symbol '%r1'" );
			expect_error( module_text( ".reg .b32 %r1; .reg .b32 %r<2>;" ), "%r",
			    "duplicate symbol '%r1'" );
			expect_error( module_text( ".reg .b32 n;" ), "n", "duplicate symbol 'n'" );
			expect_error( module_text( "same: ret; same: ret;" ), "same",
			    "duplicate symbol 'same'" );
			expect_error( instructions( "%r: ret;" ), "%r", "duplicate symbol '%r'" );
			expect_error( instructions( "bra nowhere;" ), "nowhere",
			    "undefined symbol 'nowhere'" );
			expect_error( instructions( "add.u32 %r, %missing, 0;" ), "%missing",
			    "undefined symbol '%missing'" );
			expect_error( instructions( "ld.param.u32 %r, [missing];" ), "missing",
			    "undefined symbol 'missing'" );
			expect_error( instructions( "done: ld.param.u32 %r, [done];" ), "done",
			    "symbol has the wrong operand kind" );
			expect_error( instructions( "ld.global.u32 %r, [ptr];" ), "ptr",
			    "symbol has the wrong operand kind" );
			expect_error( instructions( "done: add.u32 %r, done, 0;" ), "done",
			    "symbol has the wrong operand kind" );
			expect_error(
			    instructions( "bra %r;" ), "%r", "symbol has the wrong operand kind" );
			expect_error( instructions( "@%missing bra done; done: ret;" ), "%missing",
			    "undefined symbol '%missing'" );
			expect_error(
			    instructions( "@n ret;" ), "n", "symbol has the wrong operand kind" );
			expect_error( instructions( "done: @done ret;" ), "done",
			    "symbol has the wrong operand kind" );
			expect_error( module_text( "ret;" ) + " .visible .entry kernel() {}",
			    "kernel", "duplicate entry name" );
		}

		TEST( Module, ParsesFloatingLiteralKindsBitsAndSignedSpans )
		{
			struct literal_case
			{
				std::string_view spelling;
				std::uint64_t value;
				literal_kind kind;
			};
			constexpr auto single = literal_kind::single_precision_bits;
			constexpr auto real = literal_kind::double_precision;
			constexpr literal_case cases[]{ { "0f3F800000", 0x3f800000, single },
			    { "0F7fC00001", 0x7fc00001, single }, { "0f00000000", 0, single },
			    { "0d3FF0000000000000", 0x3ff0000000000000, real },
			    { "0Dfff8000000000001", 0xfff8000000000001, real },
			    { "-0d3FF0000000000000", 0xbff0000000000000, real },
			    { "+0d3FF0000000000000", 0x3ff0000000000000, real },
			    { "1.5", 0x3ff8000000000000, real },
			    { "-1.5", 0xbff8000000000000, real },
			    { "+2.5", 0x4004000000000000, real },
			    { "1e2", 0x4059000000000000, real },
			    { "-1E2", 0xc059000000000000, real },
			    { "1.", 0x3ff0000000000000, real }, { ".5", 0x3fe0000000000000, real },
			    { "0.1", 0x3fb999999999999a, real }, { "0.0", 0, real },
			    { "-0.0", 0x8000000000000000, real }, { "5e-324", 1, real },
			    { "1e308", 0x7fe1ccf385ebc8a0, real },
			    { "17976931348623157e292", 0x7fefffffffffffff, real },
			    { "7", 7, literal_kind::integer },
			    { "-0x1", 0xffffffffffffffff, literal_kind::integer } };
			for ( const auto& [ spelling, value, kind ] : cases )
			{
				SCOPED_TRACE( spelling );
				const auto text = instructions(
				    "mov.b64 %rd, " + std::string( spelling ) + ";" );
				const auto parsed = parse_module( text );
				ASSERT_TRUE( parsed ) << parsed.error().message;
				const auto& source = std::get<move_value>(
				    parsed->entries.front().instructions.front().operation )
				                         .source;
				const auto literal = std::get<immediate>( source.value );
				EXPECT_EQ( literal.value, value );
				EXPECT_EQ( literal.kind, kind );
				expect_span( text, source.span, spelling );
			}
			for ( const auto spelling : { "1e309", "-1e400" } )
			{
				const std::string_view magnitude
				    = std::string_view( spelling )
				          .substr( spelling[ 0 ] == '-' ? 1 : 0 );
				expect_error(
				    instructions( "mov.b64 %rd, " + std::string( spelling ) + ";" ),
				    magnitude, "floating-point literal is out of range" );
			}
			for ( const auto spelling :
			    { "-0f3F800000", "+0f3F800000", "-0F00000000" } )
			{
				expect_error(
				    instructions( "mov.b32 %r, " + std::string( spelling ) + ";" ),
				    std::string_view( spelling ).substr( 1 ),
				    "single-precision hexadecimal literals cannot be used in "
				    "constant expressions" );
			}
			const auto version = parse_module(
			    ".version 9.5 .target sm_80 .address_size 64 .visible "
			    ".entry kernel() { .reg .b64 %rd; mov.b64 %rd, 9.5; }" );
			ASSERT_TRUE( version ) << version.error().message;
			EXPECT_EQ( version->header.version_major, 9u );
			EXPECT_EQ( version->header.version_minor, 5u );
		}

		TEST( Module, FoldsFloatingExpressionsInDoublePrecisionBeforeUse )
		{
			constexpr auto real = literal_kind::double_precision;
			constexpr auto integer = literal_kind::integer;
			struct example
			{
				std::string_view spelling;
				std::uint64_t bits;
				literal_kind kind;
			};
			constexpr example cases[]{
			    { "+2.0 + 3.0 * -(1.5 - .5) / 2.0", 0x3fe0000000000000, real },
			    { "8.0 / 2.0 / 2.0", 0x4000000000000000, real },
			    { "-0.0 * 3.0", 0x8000000000000000, real },
			    { "-0.0 + 0.0", 0, real },
			    { "-0D7ff0000000000001", 0xfff0000000000001, real },
			    { "0d7ff0000000000001 + 1.0", 0x7ff8000000000001, real },
			    { "0d7ff8000000001234 * 0dfff8000000005678", 0xfff8000000005678, real },
			    { "0d7ff8000000001234 / 0dfff8000000005678", 0x7ff8000000001234, real },
			    { "0d7ff0000000000000 * 0.0", 0xfff8000000000000, real },
			    { "0d7fefffffffffffff * 2.0", 0x7ff0000000000000, real },
			    { "0d0000000000000003 / 2.0", 2, real },
			    { "9007199254740992.0 + 1.0 - 9007199254740992.0", 0, real },
			    { "1.0 < 2.0 ? -0.0 : 1.0", 0x8000000000000000, real },
			    { "(0 ? 1.0 : 0b10 ? 2.0 : 3.0) + .5", 0x4004000000000000, real },
			    { "0.0 == -0.0", 1, integer },
			    { "0d7ff8000000000001 != 1.0", 1, integer },
			    { "0d7ff8000000000001 <= 1.0", 0, integer },
			    { "1.0 >= 0d7ff8000000000001", 0, integer },
			    { "(2.0 > 1.0) - 2 < 0", 1, integer },
			    { "1.0 + .5 < 2.0 && 4.0 >= 2.0 ? 010 : 0b11", 8, integer },
			};
			for ( const auto& [ spelling, bits, kind ] : cases )
			{
				SCOPED_TRACE( spelling );
				const auto text = instructions(
				    "mov.b64 %rd, " + std::string( spelling ) + ";" );
				const auto parsed = parse_module( text );
				ASSERT_TRUE( parsed ) << parsed.error().message;
				const auto& source = std::get<move_value>(
				    parsed->entries.front().instructions.front().operation )
				                         .source;
				const auto literal = std::get<immediate>( source.value );
				EXPECT_EQ( literal.kind, kind );
				EXPECT_EQ( literal.value, bits );
				expect_span( text, source.span, spelling );
			}
		}

		TEST( Module, RoundsFloatingInitializersOnceAndUsesComparisonsAsIntegers )
		{
			const auto parsed = parse_module( std::string( header )
			    + ".global .f32 values[] = { 1.0 + 0d3e70000000000000, "
			      "1.0 + 0d3e70000001000000, 0d36a0000000000000 * 1.5, "
			      "0.0 / -2.0, 16777216.0 + 1.0 - 16777216.0 };\n"
			      ".global .u8 flag = 0xFF(1.0 < 2.0);\n"
			      ".visible .entry k() { .reg .b32 %r; "
			      "ld.global.b32 %r, [values+(2.0 > 1.0)*4]; }" );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			EXPECT_EQ( parsed->variables[ 0 ].initializer,
			    ( std::vector<std::uint8_t>{ 0, 0, 128, 63, 1, 0, 128, 63, 2, 0, 0, 0,
			        0, 0, 0, 128, 0, 0, 128, 63 } ) );
			EXPECT_EQ( parsed->variables[ 1 ].initializer,
			    ( std::vector<std::uint8_t>{ 1 } ) );
			EXPECT_EQ(
			    std::get<load>( parsed->entries[ 0 ].instructions[ 0 ].operation )
			        .address.offset,
			    4 );
		}

		TEST( Module, LocatesInvalidOrUnsupportedConstantExpressions )
		{
			const auto expression = []( std::string_view value )
			{ return instructions( "mov.b64 %rd, " + std::string( value ) + ";" ); };
			for ( const auto value : { "1/0", "0 && 1/0", "1 ? 3 : 7/(2-2)" } )
			{
				expect_error( expression( value ), "/",
				    "division by zero in constant expression" );
			}
			expect_error(
			    expression( "8 % 0" ), "%", "division by zero in constant expression" );
			expect_error( expression( "(1<<63)/-1" ), "/",
			    "signed division overflow in constant expression" );
			expect_error(
			    expression( "(.s32)1" ), ".s32", "expected .s64 or .u64 cast" );
			expect_error( expression( "1 ? 2" ), ";", "expected ':'" );
			expect_error( expression( "(2 << 1" ), ";", "expected ')'" );
			expect_error(
			    expression( "1 + %rd" ), "%rd", "expected an integer literal" );
			expect_error( expression( "7%3" ), "%3", "expected ';'" );
			for ( const auto op : { "+", "*", "<", "==" } )
			{
				expect_error( expression( "1 " + std::string( op ) + " 2.0" ), op,
				    "cannot mix integer and floating-point constant operands" );
				expect_error( expression( "1.0 " + std::string( op ) + " 2" ), op,
				    "cannot mix integer and floating-point constant operands" );
			}
			for ( const auto op : { "%", "<<", ">>", "&", "|", "^", "&&", "||" } )
			{
				expect_error( expression( "1.0 " + std::string( op ) + " 2.0" ), op,
				    "operator requires integer operands" );
			}
			for ( const auto op : { "~", "!" } )
			{
				expect_error( expression( std::string( op ) + "1.0" ), op,
				    "operator requires an integer operand" );
			}
			for ( const auto cast : { ".s64", ".u64" } )
			{
				expect_error(
				    expression( "(" + std::string( cast ) + ")(1.0 + .5)" ), cast,
				    "cannot cast a floating-point constant to an integer" );
			}
			expect_error(
			    expression( "(.f64)1" ), ".f64", "expected .s64 or .u64 cast" );
			expect_error( expression( "1.0 ? 2 : 3" ), "?",
			    "conditional requires an integer predicate" );
			for ( const auto value : { "1 ? 2.0 : 3", "0 ? 2 : 3.0" } )
			{
				expect_error( expression( value ), "?",
				    "conditional arms must both be integers or both "
				    "floating-point" );
			}
			for ( const auto value :
			    { "1.0 / -0.0", "0.0 / 0.0", "1 ? 2.0 : 3.0 / (1.0-1.0)" } )
			{
				expect_error( expression( value ), "/",
				    "division by zero in constant expression" );
			}
			for ( const auto value : { "(0f3f800000)", "0f3f800000 + 1.0",
			          "1.0 == 0f3f800000", "1 ? 1.0 : 0f3f800000" } )
			{
				expect_error( expression( value ), "0f3f800000",
				    "single-precision hexadecimal literals cannot be used in "
				    "constant expressions" );
			}
			expect_error( expression( std::string( 128, '!' ) + "4" ), "4",
			    "constant expression nested too deeply" );
			expect_error( module_text( ".local .u32 x[1+2];" ), "+", "expected ']'" );
			expect_error( module_text( ".reg .b32 %r<1+2>;" ), "+", "expected '>'" );
		}

		TEST( Module, FoldsInitializerMaskAndElementExpressions )
		{
			const auto parsed = parse_module( std::string( header )
			    + ".global .u8 bytes[010] = { 0xFF(WARP_SZ*2), 0xFF00(5<<8), ~0 };\n"
			      ".global .u64 ptr = generic(bytes)+(3*2-2);\n"
			      ".global .u32 data[WARP_SZ];\n"
			      ".visible .entry k() { .reg .u32 %r<0b10>; "
			      "ld.global.u32 %r0, data[(WARP_SZ-1)*2]; "
			      "ld.global.u32 %r1, data[%r0+(1<<2)]; }" );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			EXPECT_EQ( parsed->variables[ 0 ].count, 8u );
			EXPECT_EQ( parsed->variables[ 0 ].initializer,
			    ( std::vector<std::uint8_t>{ 64, 5, 255 } ) );
			ASSERT_EQ( parsed->variables[ 1 ].addresses.size(), 1u );
			EXPECT_EQ( parsed->variables[ 1 ].addresses[ 0 ].addend, 4u );
			EXPECT_EQ( parsed->variables[ 2 ].count, 32u );
			const auto& values = parsed->entries[ 0 ].instructions;
			EXPECT_EQ( std::get<load>( values[ 0 ].operation ).address.offset, 248 );
			const auto& index = std::get<load>( values[ 1 ].operation ).address.element;
			ASSERT_TRUE( index );
			EXPECT_EQ( index->addend, 4u );
		}

		TEST( Module, PreservesLexicalFailuresAndUnsupportedOperandSyntax )
		{
			for ( const auto literal :
			    { "0b102", "0BU", "09", "12u", "0x", "0xG", "12foo" } )
			{
				expect_error( instructions( "add.u32 %r, %s, "
				                  + std::string( literal ) + ";" ),
				    literal, "malformed integer literal" );
			}
			for ( const auto literal :
			    { "0f3f80000", "0d3ff", "1.5f", "1e", "2.5e+x" } )
			{
				expect_error(
				    instructions( "mov.b32 %r, " + std::string( literal ) + ";" ),
				    literal, "malformed floating-point literal" );
			}
			expect_error( instructions( "add.u32 %r, %s, -%r;" ), "%r",
			    "expected an integer literal" );
			expect_error(
			    instructions( "add.u32 %r|%p, %s, 1;" ), "|", "expected ','" );
			expect_error( instructions( "add.u32 %r, %s, _;" ), "_",
			    "expected an integer literal" );
			expect_error(
			    instructions( "add.u32 _, %s, 1;" ), "_", "expected a symbol name" );
			expect_error( instructions( "ld.global.u32 %r, [1.5];" ), "1.5",
			    "expected a symbol name" );
			expect_error( instructions( "ld.global.u32 %r, [-1.5];" ), "[-1.5]",
			    "absolute addresses are unsupported: ptxas accepts them only in "
			    ".local, "
			    "whose layout it owns" );
			expect_error( instructions( "ld.global.u32 %r, [%rd+1.5];" ), "1.5",
			    "expected an integer constant expression" );
			expect_error(
			    instructions( "st.global.u32 [%rd], {%r, %s};" ), ",", "expected '}'" );
			expect_error( module_text( ";" ), ";", "expected an instruction or label" );
			expect_error( module_text( "7" ), "7", "expected an instruction or label" );
			expect_error(
			    module_text( "{ ret;" ), "", "expected an instruction or label" );
			expect_error( module_text( ".shared .u32 data" ), "}", "expected ';'" );
			expect_error(
			    module_text( "bad.name: ret;" ), "bad.name", "expected a label name" );
			expect_error( module_text( "ret;" ) + " /* unterminated", "/* unterminated",
			    "unterminated block comment" );
			expect_error(
			    std::string( header ) + "#define X 1", "#", "unsupported character" );
		}

		TEST( Module, ParsesKernelParameterAggregatesAttributesAndAddresses )
		{
			const auto text = module_text( ".reg .b32 %r; .reg .b64 %rd;\nmov.b64 %rd, "
			                               "s;\nld.param.u32 %r, [%rd+4];",
			    ".param .align 8 .b8 s[24], .param .f32 f, .param .f64 d, "
			    ".param .u64 .ptr .global .align 16 p, .param .u32 .ptr.shared.align 8 "
			    "q, "
			    ".param .align 4 .s32 t[8], .param .f16 h" );
			const auto parsed = parse_module( text );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			const auto& entry = parsed->entries.front();
			ASSERT_EQ( entry.parameters.size(), 7u );
			const auto expect_parameter
			    = [ & ]( std::size_t index, scalar_type type, std::uint64_t count,
			          std::uint32_t alignment )
			{
				EXPECT_EQ( entry.parameters[ index ].type, type ) << index;
				EXPECT_EQ( entry.parameters[ index ].count, count ) << index;
				EXPECT_EQ( entry.parameters[ index ].alignment, alignment )
				    << index;
			};
			expect_parameter( 0, { type_class::bit, 8 }, 24, 8 );
			expect_parameter( 1, { type_class::floating_point, 32 }, 0, 4 );
			expect_parameter( 2, { type_class::floating_point, 64 }, 0, 8 );
			expect_parameter( 3, { type_class::unsigned_integer, 64 }, 0, 8 );
			expect_parameter( 4, { type_class::unsigned_integer, 32 }, 0, 4 );
			expect_parameter( 5, { type_class::signed_integer, 32 }, 8, 4 );
			expect_parameter( 6, { type_class::floating_point, 16 }, 0, 2 );
			const auto& move
			    = std::get<move_value>( entry.instructions[ 0 ].operation );
			EXPECT_EQ( std::get<parameter_id>( move.source.value ).index, 0u );
			const auto& load = std::get<ptx::load>( entry.instructions[ 1 ].operation );
			EXPECT_EQ( std::get<register_id>( load.address.base ).index, 1u );
			EXPECT_EQ( load.address.offset, 4 );
		}

		TEST( Module, KeepsPointerSpaceAndAlignmentApartFromFormalAlignment )
		{
			const auto text = module_text( "ret;",
			    ".param .u64 .ptr .global .align 16 p, "
			    ".param .u32 .ptr.shared.align 8 q, .param .u64 .ptr r, "
			    ".param .u64 .ptr.const s, .param .u32 .ptr.align 4 t, "
			    ".param .u32 .ptr.local u, .param .u64 plain" );
			const auto parsed = parse_module( text );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			const auto& parameters = parsed->entries.front().parameters;
			ASSERT_EQ( parameters.size(), 7u );
			const auto expect_parameter
			    = [ & ]( std::size_t index, std::optional<memory_space> space,
			          std::uint32_t pointer_alignment, std::uint32_t alignment )
			{
				EXPECT_EQ( parameters[ index ].pointer_space, space ) << index;
				EXPECT_EQ(
				    parameters[ index ].pointer_alignment, pointer_alignment )
				    << index;
				EXPECT_EQ( parameters[ index ].alignment, alignment ) << index;
			};
			expect_parameter( 0, memory_space::global, 16, 8 );
			expect_parameter( 1, memory_space::shared, 8, 4 );
			// An unqualified `.ptr` means generic, not absent.
			expect_parameter( 2, memory_space::generic, 0, 8 );
			expect_parameter( 3, memory_space::constant, 0, 8 );
			expect_parameter( 4, memory_space::generic, 4, 4 );
			expect_parameter( 5, memory_space::local, 0, 4 );
			expect_parameter( 6, std::nullopt, 0, 8 );
		}

		TEST( Module, RejectsUnsupportedDeclarationsAndMalformedSyntax )
		{
			for ( const auto type :
			    { ".v2", ".align", ".ptr", ".b256", ".bf16", ".bf16x2" } )
			{
				// `.reg .v2` declares a vector register, so its type comes next.
				const std::string offending
				    = std::string_view( type ) == ".v2" ? "%r" : type;
				expect_error( module_text( ".reg " + std::string( type ) + " %r;" ),
				    offending, "unknown type '" + offending + "'" );
				if ( std::string_view( type ) != ".align"
				    && std::string_view( type ) != ".v2" )
				{
					expect_error( module_text( "ret;",
					                  ".param " + std::string( type ) + " n" ),
					    type, "unknown type '" + std::string( type ) + "'" );
				}
			}
			expect_error( module_text( ".reg .v2 .pred %p;" ), ".v2",
			    "predicate registers cannot be vectors" );
			expect_error( module_text( ".reg .v4 .f64 %d;" ), ".v4",
			    "vectors cannot exceed 128 bits" );
			expect_error( module_text( ".reg .v2 .f32 %v;\nmov.f32 %v.z, 0f00000000;" ),
			    "%v.z", "'.z' is not an element of a 2-element vector register" );
			expect_error(
			    module_text( ".reg .v2 .f32 %v;\n.reg .f32 %f;\nadd.f32 %v, %f, %f;" ),
			    "%v",
			    "vector registers are only vector operands; name an element with .x, "
			    ".y, "
			    ".z, or .w" );
			expect_error( module_text( "ret;", ".param .pred n" ), ".pred",
			    "predicate variables must be declared in the register state space" );
			expect_error( module_text( "ret;", ".param .f32 .ptr n" ), ".ptr",
			    "'.ptr' requires a 32- or 64-bit integer parameter" );
			expect_error( module_text( "ret;", ".param .u64 .ptr.param n" ),
			    ".ptr.param", "unsupported parameter attribute '.param'" );
			expect_error( module_text( "ret;", ".param .u64 .ptr .align 3 n" ), "3",
			    "alignment must be a power of two" );
			expect_error( module_text( "ret;", ".param .b8 n[]" ), "n",
			    "kernel parameter arrays must be sized" );
			expect_error( module_text( "ret;", ".param .u64 .ptr n[2]" ), "n",
			    "'.ptr' parameters cannot be arrays" );
			for ( const auto count : { "0", "4294967296", "18446744073709551615" } )
			{
				expect_error(
				    module_text( ".reg .b32 %r<" + std::string( count ) + ">;" ),
				    count, "register bank size is out of range" );
			}
			expect_error( module_text( "ret;", ".param .u32 n[2][2]" ), "n",
			    "multidimensional parameter arrays are unsupported" );
			expect_error( module_text( ".reg .u32 %r[2];" ), "[", "expected ';'" );
			expect_error( module_text( ".reg .b32 %r ret;" ), "ret", "expected ';'" );
			expect_error( instructions( "add.u32 %r %s, 1;" ), "%s", "expected ','" );
			expect_error( instructions( "add.u32 %r, %s, ;" ), ";",
			    "expected an integer literal" );
			expect_error( instructions( "ret 1;" ), "1", "expected ';'" );
			expect_error( instructions( "ret" ), "}", "expected ';'" );
			expect_error( instructions( "ld.param.u32 %r, [n;" ), ";", "expected ']'" );
			expect_error(
			    instructions( "ld.global.u32 %r, %rd;" ), "%rd", "expected '['" );
			expect_error(
			    module_text( "ret;", ".param .u32 n," ), ")", "expected .param" );
			expect_error( module_text( "ret;" ) + " junk", "junk",
			    "expected an entry, function, or variable declaration" );
			expect_error( module_text( "ret;" ) + " }", "}",
			    "expected an entry, function, or variable declaration" );
			constexpr std::string_view missing_definition
			    = "expected at least one entry or .visible .func definition";
			expect_error( std::string( header ), "", missing_definition );
			expect_error( std::string( header ) + ".visible .entry kernel() { ret;", "",
			    "expected an instruction or label" );
			expect_error(
			    std::string( header ) + ".func device() {}", "", missing_definition );
			expect_error( std::string( header ) + ".visible .func device();", "",
			    missing_definition );
			expect_error(
			    std::string( header ) + ".global .u32 data;", "", missing_definition );
			expect_error( std::string( header ) + ".weak .entry kernel() {}", ".weak",
			    "expected .visible" );
			const auto bare
			    = parse_module( std::string( header ) + ".entry kernel() {}" );
			ASSERT_TRUE( bare ) << bare.error().message;
			EXPECT_EQ( bare->entries.front().kind, entry_kind::kernel );
		}

		TEST( Module, AcceptsVisibleDeviceDefinitionWithoutKernel )
		{
			const auto parsed = parse_module(
			    std::string( header ) + ".visible .func device() { ret; }" );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			ASSERT_EQ( parsed->entries.size(), 1u );
			const auto& function = parsed->entries.front();
			EXPECT_EQ( function.kind, entry_kind::function );
			EXPECT_EQ( function.linkage, linkage_kind::visible );
			EXPECT_TRUE( function.defined );
		}

		TEST( Module, SkipsDebugInformationAndRecordsPerformanceDirectives )
		{
			const auto text = std::string( header )
			    + ".file 1 \"a \\\"b\\\".cu\"\n"
			      ".func f()\n.noreturn\n{\n.loc 1 5 0\n$L__func_begin0:\n"
			      ".loc 2 7 2, function_name $L__info_string0, inlined_at 1 9 "
			      "3\ntrap;\n}\n"
			      ".visible .entry kernel(.param .u32 n)\n.maxntid 128, "
			      "2\n.minnctapersm 2\n"
			      ".maxnreg 40\n.pragma \"nounroll\";\n{\n.loc 1 20 0\n"
			      "loop:\n.pragma \"nounroll\";\nbra.uni loop;\n}\n"
			      ".visible .entry exact(.param .u32 n)\n.reqntid 32, 1, "
			      "2\n{\nret;\n}\n"
			      ".file 2 \"b.cu\", 1700000000, 1234\n"
			      ".section .debug_str\n{\n$L__info_string0:\n"
			      ".b8 102,0\n}\n"
			      ".section .debug_info\n{\n.b32 37\n.b8 2, 0\n.b32 .debug_abbrev\n"
			      ".b64 $L__func_begin0\n.b32 $L__func_end0-$L__func_begin0+4\n}\n";
			const auto value = parse_module( text );
			ASSERT_TRUE( value ) << value.error().message;
			ASSERT_EQ( value->entries.size(), 3u );
			EXPECT_TRUE( value->entries[ 0 ].performance.noreturn );
			EXPECT_EQ( value->entries[ 0 ].instructions.size(), 1u );
			EXPECT_EQ( value->entries[ 0 ].labels.size(), 1u );
			const auto& performance = value->entries[ 1 ].performance;
			ASSERT_TRUE( performance.max_threads );
			EXPECT_EQ( performance.max_threads->value,
			    ( std::array<std::uint32_t, 3>{ 128, 2, 1 } ) );
			expect_span( text, performance.max_threads->span, ".maxntid" );
			ASSERT_TRUE( performance.min_blocks );
			EXPECT_EQ( performance.min_blocks->value, 2u );
			ASSERT_TRUE( performance.max_registers );
			EXPECT_EQ( performance.max_registers->value, 40u );
			EXPECT_FALSE( performance.required_threads );
			ASSERT_TRUE( value->entries[ 2 ].performance.required_threads );
			EXPECT_EQ( value->entries[ 2 ].performance.required_threads->value,
			    ( std::array<std::uint32_t, 3>{ 32, 1, 2 } ) );
		}

		TEST( Module, AcceptsMixedSourceLanguagesOnFunctionAndKernelDefinitions )
		{
			const auto text = std::string( header )
			    + ".func f() .language \"UNKNOWN\", \"PtX\", \"NVVM\", \"CUDA C++\", "
			      "\"Cuda C++ Tile\", \"tile IR\", \"python-cutile\", \"Fortran\", "
			      "\"OptiX\" { ret; }\n"
			      ".visible .entry k() .maxntid 64 .language 0, 1, 2, 3, 3, 4, 5, 6, "
			      "0x7, 8, 9, 10 "
			      ".maxnreg 42 { trap; ret; }";
			const auto value = parse_module( text );
			ASSERT_TRUE( value ) << value.error().message;
			ASSERT_TRUE( value->language );
			EXPECT_EQ( value->language->offset, text.find( ".language" ) );
			ASSERT_EQ( value->entries.size(), 2u );
			EXPECT_EQ( value->entries[ 0 ].instructions.size(), 1u );
			EXPECT_EQ( value->entries[ 1 ].instructions.size(), 2u );
			ASSERT_TRUE( value->entries[ 1 ].performance.max_registers );
			EXPECT_EQ( value->entries[ 1 ].performance.max_registers->value, 42u );
		}

		TEST( Module, RejectsInvalidLanguageCodesAndPlacement )
		{
			const auto start = std::string( header ) + ".visible .entry k() .language ";
			expect_error(
			    start + "\"cuda\" { ret; }", "\"cuda\"", "unknown source language" );
			expect_error( start + "\"ptx\", 0xb { ret; }", "0xb",
			    "language code is out of range" );
			expect_error( start + "-1 { ret; }", "-",
			    "expected a language string or integer code" );
			expect_error( start + "3, { ret; }", "{",
			    "expected a language string or integer code" );
			expect_error( start + "3 .language 4 { ret; }", ".language",
			    "duplicate directive '.language'" );
			expect_error( module_text( "ret;" ) + ".func f() .language 1;", ";",
			    ".language requires a function body" );
		}

		TEST( Module, ResolvesIntermediateLocationsAndResumesPtxAfterEachSection )
		{
			const auto text = std::string( header )
			    + ".func f() { .loc 1 4 0 .loc_intermediate 2 71 0 ret; }\n"
			      ".file 1 \"a.cu\" .file 2 \"a.ir\", 1, 2 .file 3 \"b.ir\"\n"
			      ".nv_intermediate_source_section {\n"
			      ".code_block { .ir_name: \"TileIR\" .sourceFileName: 0x2 "
			      ".source_begin\n"
			      "#tile<@foo> { /* unterminated \"\n.source_end\n}\n"
			      ".code_block { .ir_name: \"TileIR\" .sourceFileName: 3 "
			      ".source_begin\n"
			      "} } } $ #\n.source_end\n} }\n"
			      ".visible .entry k() { .reg .pred %p;\n"
			      ".loc 1 11 15 // location\n.loc_intermediate 3 24 23\n@%p ret; trap; "
			      "}\n"
			      ".nv_intermediate_source_section {\n"
			      ".code_block { .ir_name: \"TileIR\" .sourceFileName: 2 "
			      ".source_begin\n"
			      "not PTX\n.source_end\n} }\n"
			      ".visible .entry final_kernel() { ret; }";
			const auto value = parse_module( text );
			ASSERT_TRUE( value ) << value.error().message;
			ASSERT_TRUE( value->loc_intermediate );
			EXPECT_EQ(
			    value->loc_intermediate->offset, text.find( ".loc_intermediate" ) );
			ASSERT_TRUE( value->intermediate_source_section );
			EXPECT_EQ( value->intermediate_source_section->offset,
			    text.find( ".nv_intermediate_source_section" ) );
			ASSERT_EQ( value->entries.size(), 3u );
			EXPECT_EQ( value->entries[ 0 ].instructions.size(), 1u );
			ASSERT_EQ( value->entries[ 1 ].instructions.size(), 2u );
			EXPECT_TRUE( value->entries[ 1 ].instructions[ 0 ].guard );
			expect_span(
			    text, value->entries[ 1 ].instructions[ 1 ].opcode_span, "trap" );
			EXPECT_EQ( value->entries[ 2 ].name, "final_kernel" );
		}

		TEST( Module, RequiresPairedIntermediateLocationsForOneInstructionAndADefinedFile )
		{
			for ( const auto prefix : { "", ".loc 1 2 3 ret;", ".loc 1 2 3 L:" } )
			{
				expect_error( module_text( std::string( prefix )
				                  + " .loc_intermediate 2 4 5 ret;" ),
				    ".loc_intermediate",
				    ".loc_intermediate must immediately follow .loc" );
			}
			const std::string pair = ".loc 1 2 3 .loc_intermediate 42 4 5";
			expect_error( module_text( pair + " ret;" ) + ".file 1 \"a.cu\"", "42",
			    "undefined .loc_intermediate file index" );
			expect_error( module_text( pair + ", inlined_at 1 2 3 ret;", "" ), ",",
			    ".loc_intermediate does not accept attributes" );
			constexpr std::string_view missing
			    = "expected an instruction immediately after .loc_intermediate";
			expect_error( module_text( pair ), "}", missing );
			expect_error( module_text( pair + " L: ret;" ), "L", missing );
			expect_error( module_text( pair + " .reg .b32 %r;" ), ".reg", missing );
			expect_error( module_text( pair + " .loc_intermediate 2 3 4 ret;" ),
			    ".loc_intermediate", missing );
		}

		TEST( Module, RejectsMalformedIntermediateSectionsWithoutSkippingPtx )
		{
			const auto start = module_text( "ret;" )
			    + "\n.file 2 \"a.ir\"\n.nv_intermediate_source_section { ";
			expect_error( start + "}", "}", "expected .code_block" );
			const auto block = start + ".code_block { .ir_name: ";
			expect_error( block + "\"NVVM\"", "\"NVVM\"",
			    "expected \"TileIR\" intermediate language" );
			const auto file = block + "\"TileIR\" .sourceFileName: ";
			expect_error(
			    file + "31 .source_begin\n#x\n.source_end\n} } .file 0x1f \"b.ir\"",
			    "31", ".sourceFileName requires a preceding .file" );
			expect_error(
			    file + "2 .source_end", ".source_end", "expected .source_begin" );
			expect_error( file + "2 .source_begin #x .source_end } }", ".source_begin",
			    "expected a newline after .source_begin" );
			expect_error(
			    file + "2 .source_begin\n#x\n} }\n.visible .entry k() { ret; }",
			    ".source_begin", "unterminated .source_begin" );
			const auto nested = file
			    + "2 .source_begin\n#x\n} }\n.visible .entry k() { ret; }\n"
			      ".nv_intermediate_source_section { .code_block { .ir_name: "
			      "\"TileIR\" .sourceFileName: 2 .source_begin\n"
			      "#y\n.source_end\n} }";
			const auto parsed = parse_module( nested );
			ASSERT_FALSE( parsed );
			EXPECT_EQ( parsed.error().span.offset, nested.find( ".source_begin" ) );
			EXPECT_EQ( parsed.error().message, "unterminated .source_begin" );
			const auto end = file + "2 .source_begin\n#x\n.source_end\n}";
			expect_error(
			    end + " .visible .entry k() { ret; }", ".visible", "expected '}'" );
			expect_error( end + " } #", "#", "unsupported character" );
		}

		TEST( Module, BindsByteMasksOnlyToTheFollowingLoad )
		{
			const auto text = std::string( header )
			    + ".func f() { .reg .b32 %v; .reg .b64 %x;\n"
			      ".pragma \"frequency 0\";\n.pragma \"used_bytes_mask 0xf\";\n"
			      "ld.u32 %v, [%x]; ret; }\n"
			      ".visible .entry kernel()\n.pragma \"nounroll\", "
			      "\"mma_throughput\";\n"
			      "{\n"
			    + std::string( registers )
			    + ".pragma \"enable_smem_spilling\";\n"
			      "loop:\n.pragma \"frequency 32\", \"used_bytes_mask 0x7\";\n"
			      "@%p ld.global.u32 %r, [%rd];\nand.b32 %r, %r, 0xffffff;\n"
			      "ld.global.u32 %s, [%rd+4];\n"
			      ".pragma \"used_bytes_mask 0xf\";\n"
			      "ld.global.nc.v2.u32 {%r, %s}, [%rd];\nret;\n}";
			const auto parsed = parse_module( text );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			ASSERT_EQ( parsed->entries.size(), 2u );
			const auto& kernel = parsed->entries[ 1 ];
			ASSERT_TRUE( kernel.frequency );
			expect_span( text, *kernel.frequency, "\"frequency 32\"" );
			EXPECT_TRUE( kernel.mma_throughput );
			EXPECT_TRUE( kernel.enable_smem_spilling );
			const auto& ops = kernel.instructions;
			ASSERT_EQ( ops.size(), 5u );
			EXPECT_EQ( std::get<load>( ops[ 0 ].operation ).hints.used_bytes_mask, 7u );
			EXPECT_FALSE( std::get<load>( ops[ 2 ].operation ).hints.used_bytes_mask );
			EXPECT_EQ(
			    std::get<vector_load>( ops[ 3 ].operation ).hints.used_bytes_mask,
			    0xfu );
		}

		TEST( Module, RejectsInvalidPragmaScopeArgumentsAndLoadBinding )
		{
			for ( const auto token : { "\"frequency 32\"", "\"mma_throughput\"",
			          "\"enable_smem_spilling\"", "\"used_bytes_mask 0x7\"" } )
			{
				expect_error( std::string( header ) + ".pragma " + token
				        + ";\n.visible .entry kernel() { ret; }",
				    token, "invalid pragma scope" );
			}
			expect_error( std::string( header )
			        + ".func f() { .pragma \"mma_throughput\"; ret; }\n"
			          ".visible .entry kernel() { ret; }",
			    "\"mma_throughput\"", "invalid pragma scope" );
			for ( const auto token : { "\"frequency\"", "\"frequency -1\"",
			          "\"frequency 18446744073709551616\"", "\"frequency 32; trap;\"",
			          "\"mma_throughput 1\"", "\"enable_smem_spilling extra\"",
			          "\"used_bytes_mask\"", "\"used_bytes_mask 0x\"",
			          "\"used_bytes_mask 0x100000000\"", "\"used_bytes_mask -1\"",
			          "\"used_bytes_mask 0x7; trap;\"" } )
			{
				expect_error( instructions( std::string( ".pragma " ) + token
				                  + ";\nld.global.u32 %r, [%rd];" ),
				    token, "invalid pragma argument" );
			}
			expect_error(
			    instructions( ".pragma \"mma_throughput\", \"mma_throughput\";" ),
			    "\"mma_throughput\"", "duplicate pragma" );
			expect_error( instructions( ".pragma \"used_bytes_mask 0x10\";\n"
			                            "ld.global.u32 %r, [%rd];" ),
			    "\"used_bytes_mask 0x10\"", "used_bytes_mask exceeds load width" );
			for ( const auto next : { "", "mov.u32 %r, 1; ld.global.u32 %r, [%rd];",
			          "st.global.u32 [%rd], %r;", "ld.shared.u32 %r, [%rd];" } )
			{
				expect_error(
				    instructions(
				        std::string( ".pragma \"used_bytes_mask 0x7\";\n" )
				        + next ),
				    "\"used_bytes_mask 0x7\"",
				    "used_bytes_mask requires an immediately following global or "
				    "generic ld" );
			}
		}

		TEST( Module, RejectsUnsupportedOrMalformedDirectives )
		{
			const auto entry = []( std::string_view directives )
			{
				return std::string( header ) + ".visible .entry kernel()\n"
				    + std::string( directives ) + "\n{\nret;\n}\n";
			};
			expect_error(
			    entry( ".maxntid 0" ), "0", "directive value is out of range" );
			expect_error( entry( ".maxntid 1, 2, 3, 4" ), ",", "expected '{'" );
			expect_error( entry( ".maxnreg 4294967296" ), "4294967296",
			    "directive value is out of range" );
			expect_error( entry( ".maxntid 64\n.maxntid 64" ), ".maxntid",
			    "duplicate directive '.maxntid'" );
			expect_error(
			    entry( ".maxclusterrank 0" ), "0", "directive value is out of range" );
			expect_error( entry( ".explicitcluster\n.explicitcluster" ),
			    ".explicitcluster", "duplicate directive '.explicitcluster'" );
			expect_error( entry( ".pragma \"used_bytes_mask 0xf\";" ),
			    "\"used_bytes_mask 0xf\"", "invalid pragma scope" );
			expect_error( entry( ".pragma \"nounroll_extra\";" ), "\"nounroll_extra\"",
			    "unsupported pragma" );
			expect_error(
			    entry( ".pragma nounroll;" ), "nounroll", "expected a string literal" );
			expect_error(
			    module_text( ".loc 1 2" ), "}", "expected an integer literal" );
			expect_error( module_text( ".loc 1 2 3, discriminator 4" ), "discriminator",
			    "unsupported .loc attribute" );
			expect_error( module_text( "ret;" ) + "\n.file 1 name", "name",
			    "expected a string literal" );
			expect_error( module_text( "ret;" ) + "\n.section .text { }", ".text",
			    "unsupported section" );
			expect_error( module_text( "ret;" ) + "\n.section .debug_info { 5 }", "5",
			    "expected a .b8, .b16, .b32, or .b64 data directive" );
		}

		TEST( Module, PreservesHeadersWithoutApplyingDecompilationPolicy )
		{
			for ( const auto version : { "1.0", "2.2", "2.3", "3.0", "7.0", "9.4",
			          "9.5", "9.6", "9.10", "10.0" } )
			{
				for ( const auto target : { "sm_20", "sm_80", "sm_90a", "sm_100f",
				          "sm_999", "compute_80" } )
				{
					const auto text = ".version " + std::string( version )
					    + " .target " + target
					    + " .address_size 64 .visible .entry kernel() { ret; }";
					const auto parsed = parse_module( text );
					ASSERT_TRUE( parsed ) << parsed.error().message;
					expect_span( text, parsed->header.version_span, version );
					EXPECT_EQ( parsed->header.target, target );
					expect_span( text, parsed->header.target_span, target );
					EXPECT_EQ( parsed->header.address_size, 64u );
					ASSERT_TRUE( parsed->header.address_size_span );
					expect_span(
					    text, *parsed->header.address_size_span, "64" );
				}
			}
			for ( const auto option : { "debug", "texmode_independent",
			          "texmode_unified", "map_f64_to_f32", "unknown" } )
			{
				for ( const auto address : { "", " .address_size 32" } )
				{
					const auto text = ".version 9.5 .target sm_80,"
					    + std::string( option ) + address
					    + " .visible .entry kernel() {}";
					const auto parsed = parse_module( text );
					ASSERT_TRUE( parsed ) << parsed.error().message;
					ASSERT_EQ( parsed->header.target_options.size(), 1u );
					EXPECT_EQ(
					    parsed->header.target_options[ 0 ].name, option );
					expect_span(
					    text, parsed->header.target_options[ 0 ].span, option );
					EXPECT_EQ( parsed->header.address_size, 32u );
					EXPECT_EQ( parsed->header.address_size_span.has_value(),
					    !std::string_view( address ).empty() );
				}
			}
		}

		std::vector<std::uint8_t> words( std::initializer_list<std::uint32_t> values )
		{
			std::vector<std::uint8_t> result;
			for ( const auto value : values )
			{
				for ( unsigned byte = 0; byte < 4; ++byte )
				{
					result.push_back(
					    static_cast<std::uint8_t>( value >> ( byte * 8 ) ) );
				}
			}
			return result;
		}

		TEST( Module, SharesUnifiedUuidOnlyWithinOneVariableDeclaration )
		{
			const std::string text
			    = ".version 8.0\n.target sm_90\n.address_size 64\n"
			      ".visible .global .attribute(.unified(0xFEDCBA9876543210, "
			      "18446744073709551615U)) .align 16 .v2 .u32 a = {1, 2}, b[3];\n"
			      ".global .u32 plain;\n"
			      ".visible .entry kernel() { "
			      ".global .attribute(.unified(19,95)) .u32 c = 77; "
			      ".shared .attribute(.unified(0,0)) .u32 d; ret; }";
			const auto parsed = parse_module( text );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			const auto& variables = parsed->variables;
			ASSERT_EQ( variables.size(), 3u );
			for ( const auto& value : { &variables[ 0 ], &variables[ 1 ] } )
			{
				ASSERT_TRUE( value->unified );
				EXPECT_EQ( value->unified->front(), 0xfedcba9876543210ULL );
				EXPECT_EQ( value->unified->back(),
				    std::numeric_limits<std::uint64_t>::max() );
				expect_span( text, value->attribute_span, ".attribute" );
				EXPECT_EQ( value->linkage, linkage_kind::visible );
				EXPECT_EQ( value->alignment, 16u );
				EXPECT_EQ( value->vector, 2u );
			}
			EXPECT_EQ( variables[ 0 ].initializer, words( { 1, 2 } ) );
			EXPECT_EQ( variables[ 1 ].count, 6u );
			EXPECT_TRUE( variables[ 1 ].initializer.empty() );
			EXPECT_FALSE( variables[ 2 ].unified );
			EXPECT_EQ( variables[ 2 ].attribute_span.length, 0u );
			const auto& body = parsed->entries.front().variables;
			ASSERT_EQ( body.size(), 2u );
			EXPECT_EQ( body[ 0 ].unified, ( std::array<std::uint64_t, 2>{ 19, 95 } ) );
			EXPECT_EQ( body[ 0 ].initializer, words( { 77 } ) );
			EXPECT_EQ( body[ 1 ].space, memory_space::shared );
			EXPECT_EQ( body[ 1 ].unified, ( std::array<std::uint64_t, 2>{ 0, 0 } ) );
		}

		TEST( Module, AppliesManagedOnlyToTheAttributedDeclaration )
		{
			const std::string text = std::string( header )
			    + ".global .attribute(.managed) .u32 first = 77, second[2];\n"
			      ".global .u32 plain;\n.visible .entry kernel() { ret; }";
			const auto parsed = parse_module( text );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			const auto& variables = parsed->variables;
			ASSERT_EQ( variables.size(), 3u );
			for ( const auto* value : { &variables[ 0 ], &variables[ 1 ] } )
			{
				EXPECT_TRUE( value->managed );
				EXPECT_FALSE( value->unified );
				expect_span( text, value->attribute_span, ".attribute" );
			}
			EXPECT_EQ( variables[ 0 ].initializer, words( { 77 } ) );
			EXPECT_FALSE( variables[ 2 ].managed );
			EXPECT_EQ( variables[ 2 ].attribute_span.length, 0u );
		}

		TEST( Module, LocatesMalformedAndUnsupportedVariableAttributes )
		{
			const auto prefix = std::string( header ) + ".global .attribute";
			expect_error( prefix + " .unified(1,2)", ".unified", "expected '('" );
			expect_error(
			    prefix + "(.unknown)", ".unknown", "expected .managed or .unified" );
			expect_error( prefix + "(.managed, .managed)", ".managed",
			    "duplicate .managed attribute" );
			expect_error( prefix + "(.unified(1,2), .managed)", ".managed",
			    "cannot combine .managed and .unified attributes" );
			expect_error( prefix + "(.managed, .unified(1,2))", ".unified",
			    "cannot combine .managed and .unified attributes" );
			expect_error( prefix + "(.unified(1,2), .unified(3,4))", ".unified",
			    "duplicate .unified attribute" );
			expect_error( prefix + "(.unified(1)", ")", "expected ','" );
			expect_error( prefix + "(.unified(1,2,3))", ",", "expected ')'" );
			expect_error(
			    prefix + "(.unified(-1,2))", "-", "expected an integer literal" );
			expect_error( prefix + "(.unified(1,18446744073709551616))",
			    "18446744073709551616", "integer literal exceeds 64 bits" );
			expect_error( prefix + "(.unified(1,2) .u32 x;", ".u32", "expected ')'" );
		}

		TEST( Module, FlattensMultidimensionalAndVectorVariablesWithPaddedInitializers )
		{
			const auto text = std::string( header )
			    + ".global .u32 grid[3][2] = { { 1, 2 }, { 3, 4 } };\n"
			      ".global .s32 offset[][2] = { { -1, 0 }, { 0, -1 }, { 1, 0 } };\n"
			      ".global .v4 .f32 lanes = { 1.0, 2.0, 3.0, 4.0 };\n"
			      ".const .v2 .u32 pairs[3] = { { 5, 6 }, { 7, 8 } };\n"
			      ".global .align 4 .v4 .u32 loose;\n"
			      ".shared .v2 .u16 halves[2][2];\n"
			      ".global .u32 empty[2] = {};\n"
			      ".global .u32 cube[2][2][2] = { { { 1, 2 }, { 3, 4 } }, { { 5, 6 }, "
			      "{ 7, 8 } } };\n"
			      ".visible .entry kernel() { ret; }";
			const auto parsed = parse_module( text );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			const auto& variables = parsed->variables;
			ASSERT_EQ( variables.size(), 8u );
			EXPECT_EQ( variables[ 0 ].count, 6u );
			EXPECT_EQ( variables[ 0 ].initializer, words( { 1, 2, 3, 4 } ) );
			EXPECT_EQ( variables[ 1 ].count, 6u );
			EXPECT_FALSE( variables[ 1 ].unsized );
			EXPECT_EQ( variables[ 1 ].initializer,
			    words( { 0xffffffffu, 0, 0, 0xffffffffu, 1, 0 } ) );
			EXPECT_EQ( variables[ 2 ].vector, 4u );
			EXPECT_EQ( variables[ 2 ].count, 4u );
			EXPECT_EQ( variables[ 2 ].alignment, 16u );
			EXPECT_EQ( variables[ 2 ].initializer,
			    words( { 0x3f800000u, 0x40000000u, 0x40400000u, 0x40800000u } ) );
			EXPECT_EQ( variables[ 3 ].count, 6u );
			EXPECT_EQ( variables[ 3 ].alignment, 8u );
			EXPECT_EQ( variables[ 3 ].initializer, words( { 5, 6, 7, 8 } ) );
			EXPECT_EQ( variables[ 4 ].alignment, 4u );
			EXPECT_EQ( variable_bytes( variables[ 4 ] ), 16u );
			EXPECT_EQ( variable_bytes( variables[ 5 ] ), 16u );
			EXPECT_EQ( variables[ 5 ].alignment, 4u );
			EXPECT_TRUE( variables[ 6 ].initializer.empty() );
			EXPECT_EQ( variables[ 6 ].count, 2u );
			EXPECT_EQ( variables[ 7 ].count, 8u );
			EXPECT_EQ(
			    variables[ 7 ].initializer, words( { 1, 2, 3, 4, 5, 6, 7, 8 } ) );
		}

		TEST( Module, RejectsMisshapedNestedAndVectorInitializers )
		{
			const auto declaration = [ & ]( std::string_view value )
			{
				return std::string( header ) + std::string( value )
				    + "\n.visible .entry k() { ret; }";
			};
			// Each spelling below is also rejected by ptxas 13.5.
			expect_error( declaration( ".global .u32 a[2][2] = { 1, 2, 3, 4 };" ), "1",
			    "expected '{'" );
			expect_error(
			    declaration( ".global .u32 a[2][2] = { { 1, 2, 3 }, { 4 } };" ), "3",
			    "too many initializer elements" );
			expect_error( declaration( ".global .u32 a[3][2] = { { 1, 2 }, { 3 } };" ),
			    "{ 3 }",
			    "incomplete nested initializer lists are unsupported: ptxas packs "
			    "their "
			    "elements without the ISA's zero padding" );
			expect_error( declaration( ".global .u32 a[2][] = { { 1 } };" ), "]",
			    "expected an integer literal" );
			expect_error( declaration( ".global .v4 .u8 v = { 1, 2 };" ), "{ 1, 2 }",
			    "expected 4 vector initializer elements" );
			expect_error(
			    declaration( ".global .v2 .u32 v = 5;" ), "5", "expected '{'" );
			expect_error( declaration( ".global .v4 .f64 v;" ), ".v4 .f64",
			    "vector variables cannot exceed 128 bits" );
			expect_error( declaration( ".global .f16 h = 0x3c00;" ), "0x3c00",
			    "16-bit floating-point variables cannot have initializers" );
			expect_error(
			    declaration( ".global .bf16 h;" ), ".bf16", "unknown type '.bf16'" );
			expect_error( module_text( "ret;", ".param .v2 .u32 n" ), "n",
			    "vector parameters are unsupported" );
			expect_error( module_text( ".param .v2 .u32 staged;\nret;" ), ".param",
			    "vector .param variables are unsupported" );
		}

		TEST( Module, IndexesWideAndVectorKernelArraysByScalarElements )
		{
			const auto parsed = parse_module(
			    module_text( ".reg .b128 %q; .reg .u32 %i, %v;\n"
			                 "ld.param.b128 %q, wide[1]; ld.param.b128 %q, wide[%i];\n"
			                 "ld.param.u32 %v, pairs[1]; ld.param.u32 %v, quads[%i];",
			        ".param .b128 wide[2], .param .v2 .u32 pairs[4], "
			        ".param .align 16 .v4 .u32 quads[2]" ) );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			const auto& kernel = parsed->entries.front();
			const auto& parameters = kernel.parameters;
			ASSERT_EQ( parameters.size(), 3u );
			EXPECT_EQ( parameters[ 0 ].type, ( scalar_type{ type_class::bit, 128 } ) );
			EXPECT_EQ( parameters[ 0 ].count, 2u );
			EXPECT_EQ( parameters[ 0 ].alignment, 16u );
			for ( const auto index : { 1u, 2u } )
			{
				EXPECT_EQ( parameters[ index ].type,
				    ( scalar_type{ type_class::unsigned_integer, 32 } ) );
				EXPECT_EQ( parameters[ index ].count, 8u );
				EXPECT_EQ( parameters[ index ].alignment, index == 1 ? 8u : 16u );
			}
			const auto& values = kernel.instructions;
			ASSERT_EQ( values.size(), 4u );
			EXPECT_EQ( std::get<load>( values[ 0 ].operation ).address.offset, 16 );
			EXPECT_EQ( std::get<load>( values[ 2 ].operation ).address.offset, 4 );
			const auto& wide = std::get<load>( values[ 1 ].operation ).address.element;
			const auto& quad = std::get<load>( values[ 3 ].operation ).address.element;
			ASSERT_TRUE( wide );
			ASSERT_TRUE( quad );
			EXPECT_EQ( wide->scale, 16u );
			EXPECT_EQ( quad->scale, 4u );
		}

		TEST( Module, RejectsInvalidWideAndVectorParameterShapes )
		{
			expect_error( module_text( "ret;", ".param .b128 .ptr p" ), ".ptr",
			    "'.ptr' requires a 32- or 64-bit integer parameter" );
			expect_error( module_text( "ret;", ".param .v2 .b128 p[1]" ), ".v2 .b128",
			    "vector variables cannot exceed 128 bits" );
			expect_error( module_text( "ret;", ".param .v4 .pred p[2]" ), ".pred",
			    "predicate variables must be declared in the register state space" );
			expect_error( module_text( "ret;", ".param .v4 .u32 p[]" ), "p",
			    "kernel parameter arrays must be sized" );
			expect_error( module_text( "ret;", ".param .v2 .u32 p[2][2]" ), "p",
			    "multidimensional parameter arrays are unsupported" );
			for ( const auto declaration :
			    { ".param .b128 p[268435456]", ".param .v4 .u32 p[268435456]" } )
			{
				expect_error( module_text( "ret;", declaration ), "268435456",
				    "array size is out of range" );
			}
		}

		TEST( Module, RecordsExternalGlobalAndConstantVariables )
		{
			const auto text = std::string( header )
			    + ".extern .global .align 8 .u32 shared_counter[4];\n"
			      ".extern .const .f32 scale;\n"
			      ".extern .global .b8 tail[];\n"
			      ".visible .entry kernel() { ret; }";
			const auto parsed = parse_module( text );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			const auto& variables = parsed->variables;
			ASSERT_EQ( variables.size(), 3u );
			EXPECT_TRUE( variables[ 0 ].external );
			EXPECT_EQ( variables[ 0 ].linkage, linkage_kind::external );
			EXPECT_EQ( variables[ 0 ].count, 4u );
			EXPECT_FALSE( variables[ 0 ].unsized );
			EXPECT_EQ( variables[ 1 ].space, memory_space::constant );
			EXPECT_TRUE( variables[ 1 ].external );
			EXPECT_TRUE( variables[ 2 ].unsized );
			expect_error( std::string( header )
			        + ".extern .global .u32 x = 1;\n.visible .entry k() { ret; }",
			    "=", "external variables cannot have initializers" );
		}

		TEST( Module, ParsesAddressInitializers )
		{
			const auto text = std::string( header )
			    + ".global .u32 table[4];\n.const .u32 limit = 5;\n"
			      ".func f() { ret; }\n"
			      ".global .u64 pointers[4] = { generic(table), generic(table)+4+4, 7, "
			      "f };\n"
			      ".const .u64 limit_address = generic(limit);\n"
			      ".global .u8 packed[10] = { 1, 0xFF(generic(table)+8), "
			      "0xFF00(generic(table)+8), 0xFF0000(generic(table)+8), "
			      "0xFF000000(generic(table)+8), 0xFF00000000(generic(table)+8), "
			      "0xFF0000000000(generic(table)+8), "
			      "0xFF000000000000(generic(table)+8), "
			      "0xFF00000000000000(generic(table)+8), 9 };\n"
			      ".visible .entry kernel() { ret; }";
			const auto parsed = parse_module( text );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			const auto& pointers = parsed->variables[ 2 ];
			ASSERT_EQ( pointers.addresses.size(), 3u );
			EXPECT_EQ( pointers.addresses[ 0 ].offset, 0u );
			EXPECT_EQ( pointers.addresses[ 0 ].target,
			    ( std::variant<symbol_id, function_id>( symbol_id{ 0 } ) ) );
			EXPECT_EQ( pointers.addresses[ 0 ].addend, 0u );
			EXPECT_EQ( pointers.addresses[ 1 ].offset, 8u );
			EXPECT_EQ( pointers.addresses[ 1 ].addend, 8u );
			expect_span( text, pointers.addresses[ 1 ].span, "generic(table)+4+4" );
			EXPECT_EQ( pointers.addresses[ 2 ].offset, 24u );
			EXPECT_EQ( pointers.addresses[ 2 ].target,
			    ( std::variant<symbol_id, function_id>( function_id{ 0 } ) ) );
			EXPECT_EQ( pointers.initializer.size(), 32u );
			EXPECT_EQ( pointers.initializer[ 16 ], 7u );
			EXPECT_EQ( parsed->variables[ 3 ].addresses.size(), 1u );
			const auto& packed = parsed->variables[ 4 ];
			ASSERT_EQ( packed.addresses.size(), 1u );
			EXPECT_EQ( packed.addresses[ 0 ].offset, 1u );
			EXPECT_EQ( packed.addresses[ 0 ].addend, 8u );
			EXPECT_TRUE( packed.addresses[ 0 ].masked );
			EXPECT_EQ( packed.initializer,
			    ( std::vector<std::uint8_t>{ 1, 0, 0, 0, 0, 0, 0, 0, 0, 9 } ) );
		}

		TEST( Module, RejectsAddressInitializersWithoutCudaSpelling )
		{
			const auto declaration = [ & ]( std::string_view value )
			{
				return std::string( header )
				    + ".global .u32 x[4];\n.shared .u32 sh;\n.func f() { ret; }\n"
				    + std::string( value ) + "\n.visible .entry k() { ret; }";
			};
			expect_error( declaration( ".global .u64 p = x;" ), "x",
			    "non-generic variable addresses in initializers are unsupported: CUDA "
			    "C++ "
			    "initializers only produce generic addresses" );
			expect_error( declaration( ".global .u32 p = generic(x);" ), "generic",
			    "address initializers require a .u64 variable" );
			expect_error( declaration( ".global .b64 p = generic(x);" ), "generic",
			    "address initializers require a .u64 variable" );
			expect_error( declaration( ".global .u64 p = generic(sh);" ), "sh",
			    "only .global and .const variables can be used in initializers" );
			expect_error( declaration( ".global .u64 p = generic(p);" ), "p",
			    "self-referencing address initializers are unsupported: NVCC rejects "
			    "the "
			    "circular initializer" );
			expect_error( declaration( ".global .u64 p = generic(later);" ), "later",
			    "undefined symbol 'later'" );
			expect_error( declaration( ".global .u64 p = generic(f);" ), "f",
			    "generic() applies only to variables" );
			expect_error( declaration( ".global .u64 p = f+4;" ), "+",
			    "function addresses cannot have an offset" );
			expect_error( declaration( ".global .u8 p[2] = { 0xFF(generic(x)), "
			                           "0xFF00(generic(x)) };" ),
			    "0xFF(generic(x))",
			    "address bytes must cover one address in ascending order: CUDA C++ "
			    "cannot "
			    "spell partial addresses" );
			expect_error( declaration( ".global .u8 p[1] = { 0xFF(3 4) };" ), "4",
			    "expected ')'" );
			expect_error(
			    ".version 7.2\n.target sm_80\n.address_size 64\n"
			    ".global .u8 p[1] = { 0xFF(1546) };\n.visible .entry k() { ret; }",
			    "1546", "mask() of integer expressions requires PTX 7.3 or newer" );
			expect_error(
			    declaration( ".global .u8 p[2] = { 0xFF(generic(x)), 0xFF00(7) };" ),
			    "0xFF(generic(x))",
			    "address bytes must cover one address in ascending order: CUDA C++ "
			    "cannot "
			    "spell partial addresses" );
			expect_error( declaration( ".global .u8 p[1] = { 0xFE(generic(x)) };" ),
			    "0xFE", "unsupported mask() value" );
			expect_error( std::string( header )
			        + ".visible .entry k() { .shared .u32 sv; .global .u64 p = "
			          "generic(sv); "
			          "ret; }",
			    "sv", "only .global and .const variables can be used in initializers" );
		}

		TEST( Module, BindsNamedCallVectorsAsContiguousLanes )
		{
			const auto text = std::string( header )
			    + ".func (.reg .v2 .b32 y) f(.reg .v4 .u16 x, .reg .b32 n);\n"
			      ".func (.reg .v2 .b32 %out) f(.reg .v4 .u16 %in, .reg .b32 %n) {\n"
			      "mov.b32 %out.x, {%in.w, %in.z}; mov.b32 %out.y, %n; ret; }\n"
			      ".visible .entry k() { .reg .b64 %ptr; .reg .v4 .u16 %v;\n"
			      ".reg .v2 .b32 %r; call (%r), f, (%v, %r.y);\n"
			      "proto: .callprototype (.reg .v2 .b32 _) _ "
			      "(.reg .v4 .u16 _, .reg .b32 _);\n"
			      "call (%r), %ptr, (%v, %r.x), proto; ret; }";
			const auto parsed = parse_module( text );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			const auto& f = parsed->entries.at( 0 );
			EXPECT_EQ( f.results.at( 0 ).lanes, 2u );
			EXPECT_EQ( f.results.at( 0 ).binding.index, 0u );
			EXPECT_EQ( f.parameters.at( 0 ).lanes, 4u );
			EXPECT_EQ( f.parameters.at( 0 ).type.bits, 16u );
			EXPECT_EQ( f.parameters.at( 0 ).binding.index, 2u );
			EXPECT_EQ( f.parameters.at( 1 ).binding.index, 6u );
			EXPECT_EQ( f.registers.at( 1 ).name, "%out.y" );
			EXPECT_EQ( f.registers.at( 5 ).name, "%in.w" );
			const auto& k = parsed->entries.at( 1 );
			const auto& prototype = k.prototypes.at( 0 );
			EXPECT_EQ( prototype.results.at( 0 ).lanes, 2u );
			EXPECT_EQ( prototype.parameters.at( 0 ).lanes, 4u );
			for ( const auto i : { 0u, 1u } )
			{
				const auto& op = std::get<call>( k.instructions.at( i ).operation );
				const auto& out = op.results.at( 0 );
				const auto& in = op.arguments.at( 0 );
				const auto& scalar = op.arguments.at( 1 );
				EXPECT_EQ( out.lanes, 2u );
				EXPECT_EQ( std::get<register_id>( out.value ).index, 5u );
				EXPECT_EQ( in.lanes, 4u );
				EXPECT_EQ( std::get<register_id>( in.value ).index, 1u );
				EXPECT_EQ( scalar.lanes, 1u );
				EXPECT_EQ( std::get<register_id>( scalar.value ).index, 6u - i );
				expect_span( text, in.span, "%v" );
				expect_span( text, out.span, "%r" );
			}
		}

		TEST( Module, ResolvesUnsizedInputsAcrossForwardDefinitionsAndCallers )
		{
			const auto parsed = parse_module( std::string( header )
			    + ".global .b32 pad;\n"
			      ".func f(.param .b32 n, .param .align 4 .b8 data[]);\n"
			      ".func g(.param .b8 data[]) { ret; }\n"
			      ".func h(.param .b8 data[]) { ret; }\n"
			      ".visible .entry k() { .param .align 4 .b8 a[12];\n"
			      "call f, (1, a); { .param .b8 a[4]; call g, (a); }\n"
			      "call h; call f, (0); ret; }\n"
			      ".func f(.param .b32 n, .param .align 4 .b8 bytes[]) { ret; }\n"
			      ".visible .entry other() { .param .align 4 .b8 b[8];\n"
			      "call f, (1, b); ret; }" );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			const auto& f = parsed->entries.at( 0 );
			EXPECT_TRUE( f.defined );
			const auto& tail = f.parameters.at( 1 );
			EXPECT_EQ( tail.name, "bytes" );
			EXPECT_TRUE( tail.variadic );
			EXPECT_TRUE( tail.flattened );
			EXPECT_EQ( tail.alignment, 4u );
			EXPECT_EQ( tail.count, 12u );
			const auto& small = parsed->entries.at( 1 ).parameters.at( 0 );
			EXPECT_EQ( small.count, 4u );
			EXPECT_EQ( small.type.bits, 8u );
			const auto& omitted = parsed->entries.at( 2 ).parameters.at( 0 );
			EXPECT_TRUE( omitted.variadic );
			EXPECT_TRUE( omitted.flattened );
			EXPECT_EQ( omitted.count, 0u );
		}

		TEST( Module, RejectsMalformedCallShapesAtTheirDeclarationsOrOperands )
		{
			const auto reject = []( std::string_view source, std::string_view token )
			{
				const auto text = std::string( header ) + std::string( source )
				    + "\n.visible .entry kernel() { ret; }";
				const auto parsed = parse_module( text );
				ASSERT_FALSE( parsed ) << text;
				expect_span( text, parsed.error().span, token );
			};
			reject( ".func f(.reg .v2 .b8 x);", ".v2" );
			reject( ".func (.reg .v4 .b64 r) f();", ".v4" );
			reject( ".func f(.reg .v2 .pred x);", ".pred" );
			reject( ".func f(.param .v2 .b32 x);", "x" );
			reject( ".func f(.reg .v2 .b32 x, .reg .b32 x);", "x" );
			reject( ".func f(.reg .v2 .b32 x); .func f(.reg .b32 x) { ret; }", "f" );
			reject( ".func (.reg .v2 .b32 x) f(); .func (.reg .v4 .b32 r) f();", "f" );
			reject( ".func f(.param .b8 x[], .param .b32 n);", "x" );
			reject( ".func f(.param .u8 x[]);", "x" );
			reject( ".func (.param .b8 x[]) f();", "x" );
			reject( ".func f() { p: .callprototype _ (.param .b8 _[]); ret; }", "_" );
			reject( ".func f(.param .b8 x[]); .func f(.param .b8 x);", "f" );
			reject( ".func f(.param .b8 x[]); .func f(.param .align 4 .b8 x[]);", "f" );
			reject( ".extern .func f(.param .b8 x[]); .func f(.param .b8 x[]) { ret; }",
			    "f" );
			reject( ".func f() { .reg .b32 a,b; call f, ({a,b}); ret; }", "{" );
			reject( ".func f() { .reg .b32 a,b; call ({a,b}), f; ret; }", "{" );
		}

		TEST( Module, BindsCallTablesByVisibleDeclarationAndReusesEachList )
		{
			const auto text = std::string( header )
			    + ".func f() { ret; } .func g() { ret; }\n"
			      ".global .u64 choices[] = { f, g };\n"
			      ".visible .entry k() { .reg .b64 %ptr;\n"
			      "call %ptr, choices;\n"
			      ".const .u64 choices[1] = { g };\n"
			      "call %ptr, choices;\n"
			      "{ .global .u64 choices[1] = { f }; call.uni %ptr, choices; }\n"
			      "call %ptr, choices; ret; }\n"
			      ".visible .entry other() { .reg .b64 %ptr; call %ptr, choices; ret; "
			      "}";
			const auto parsed = parse_module( text );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			const auto& body = parsed->entries.at( 2 );
			ASSERT_EQ( body.call_targets.size(), 3u );
			constexpr std::array expected{ 0u, 1u, 2u, 1u };
			for ( std::size_t i = 0; i < expected.size(); ++i )
			{
				const auto& op
				    = std::get<call>( body.instructions.at( i ).operation );
				ASSERT_TRUE( op.signature );
				EXPECT_EQ( op.signature->kind, call_signature_kind::targets );
				EXPECT_EQ( op.signature->index, expected[ i ] );
				expect_span( text, op.signature->span, "choices" );
			}
			const auto& first = body.call_targets[ 0 ];
			EXPECT_EQ( first.span.offset, text.find( "choices" ) );
			EXPECT_EQ( first.functions.at( 0 ).index, 0u );
			EXPECT_EQ( first.functions.at( 1 ).index, 1u );
			expect_span( text, first.function_spans.at( 0 ), "f" );
			expect_span( text, first.function_spans.at( 1 ), "g" );
			EXPECT_EQ( body.call_targets[ 1 ].functions.at( 0 ).index, 1u );
			EXPECT_EQ( body.call_targets[ 2 ].functions.at( 0 ).index, 0u );
			EXPECT_EQ( parsed->variables.at( 0 ).addresses.size(), 2u );
			EXPECT_EQ( body.variables.at( 0 ).addresses.size(), 1u );
			EXPECT_EQ( body.variables.at( 1 ).addresses.size(), 1u );
			const auto& other = parsed->entries.at( 3 );
			EXPECT_EQ( other.call_targets.at( 0 ).functions.at( 1 ).index, 1u );
		}

		TEST( Module, PreservesDirectiveLabelsAlongsideCallTables )
		{
			const auto parsed = parse_module( std::string( header )
			    + ".func f() { ret; } .global .u64 targets, proto;\n"
			      ".visible .entry k() { .reg .b64 %ptr;\n"
			      "call %ptr, targets; call %ptr, proto;\n"
			      "targets: .calltargets f; proto: .callprototype _ ();\n"
			      "{ .const .u64 proto[1] = { f }; call %ptr, proto; }\n"
			      "call %ptr, proto; ret; }" );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			const auto& body = parsed->entries.at( 1 );
			ASSERT_EQ( body.call_targets.size(), 2u );
			const auto signature = [ & ]( std::size_t i )
			{
				return std::get<call>( body.instructions.at( i ).operation )
				    .signature.value();
			};
			EXPECT_EQ( signature( 0 ).kind, call_signature_kind::targets );
			EXPECT_EQ( signature( 0 ).index, 0u );
			EXPECT_EQ( signature( 1 ).kind, call_signature_kind::prototype );
			EXPECT_EQ( signature( 2 ).kind, call_signature_kind::targets );
			EXPECT_EQ( signature( 2 ).index, 1u );
			EXPECT_EQ( signature( 3 ).kind, call_signature_kind::prototype );
		}

		TEST( Module, RequiresVisibleFullyPopulatedDeviceFunctionArraysForCallTables )
		{
			const auto prefix = std::string( header )
			    + ".func f() { ret; } .visible .entry other() { ret; }\n"
			      ".global .u32 data; .visible .entry k() { .reg .b64 %ptr; ";
			const auto use = [ & ]( const char* declaration )
			{ return prefix + declaration + " call %ptr, choices; ret; }"; };
			for ( const auto* declaration :
			    { ".global .u64 choices = f;", ".global .u64 choices[1][1] = {{f}};",
			        ".const .v2 .u64 choices[1] = {{f, f}};",
			        ".global .b64 choices[1];", ".local .u64 choices[1];" } )
			{
				expect_error( use( declaration ), "choices",
				    "call table must be a one-dimensional .global or .const "
				    ".u64 array" );
			}
			for ( const auto* declaration :
			    { ".global .u64 choices[2] = {f};", ".const .u64 choices[2] = {0, f};",
			        ".global .u64 choices[1];", ".global .u64 choices[] = {};" } )
			{
				expect_error( use( declaration ), "choices",
				    "call table must be fully initialized with device "
				    "function names" );
			}
			expect_error( use( ".global .u64 choices[2] = {f, other};" ), "other",
			    "expected a device function in call table" );
			expect_error( use( ".const .u64 choices[1] = {generic(data)+8};" ),
			    "generic(data)+8", "expected a device function in call table" );
			expect_error( use( ".global .u64 choices[1] = {f+8};" ), "+",
			    "function addresses cannot have an offset" );
			expect_error( use( "{ .global .u64 choices[1] = {f}; }" ), "choices",
			    "undefined symbol 'choices'" );
			const auto late
			    = prefix + "call %ptr, choices; .const .u64 choices[1] = {f}; }";
			const auto parsed = parse_module( late );
			ASSERT_FALSE( parsed );
			EXPECT_EQ( parsed.error().span.offset, late.find( "choices" ) );
			expect_span( late, parsed.error().span, "choices" );
			EXPECT_EQ(
			    parsed.error().message, "call table must be declared before use" );
		}

		// PTX ISA 5.4.4: mask() byte initializers require PTX 7.3.
		TEST( Module, ParsesIntegerMasksBodyScopeAndKernelAddressInitializers )
		{
			const auto parsed = parse_module( std::string( header )
			    + ".visible .entry k2() { ret; }\n"
			      ".global .u8 m[3] = { 0xFF(1000 + 546), 0xFF00(131187), "
			      "0xFF0000(0x12345678 - 0x10000) };\n"
			      ".global .u64 table[2] = { k2, 0 };\n"
			      ".visible .entry k() { .global .u32 g; .global .u64 p = "
			      "generic(g)+4; "
			      "ret; }" );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			EXPECT_EQ( parsed->variables[ 0 ].initializer,
			    ( std::vector<std::uint8_t>{ 0x0a, 0x00, 0x33 } ) );
			ASSERT_EQ( parsed->variables[ 1 ].addresses.size(), 1u );
			EXPECT_EQ(
			    std::get<function_id>( parsed->variables[ 1 ].addresses[ 0 ].target )
			        .index,
			    0u );
			const auto& body = parsed->entries[ 1 ].variables;
			ASSERT_EQ( body.size(), 2u );
			ASSERT_EQ( body[ 1 ].addresses.size(), 1u );
			EXPECT_EQ( std::get<symbol_id>( body[ 1 ].addresses[ 0 ].target ).index,
			    parsed->entries[ 1 ].module_variables );
			EXPECT_EQ( body[ 1 ].addresses[ 0 ].addend, 4u );
		}
	}
}
