#include <kerneldec/cuda/emit.hh>
#include <kerneldec/ptx/lift.hh>
#include <kerneldec/ptx/module.hh>

#include <gtest/gtest.h>

#include <array>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

namespace kerneldec::cuda
{
	namespace
	{
		using namespace ir;

		ir::parameter scalar( width type )
		{
			const auto bytes = bit_count( type ) / 8u;
			return { type, bytes, bytes };
		}

		ir::module sample()
		{
			kernel entry;
			entry.name = "kernel";
			entry.name_span = { 20, 6 };
			entry.parameters = { scalar( width::b32 ), scalar( width::b64 ) };
			entry.variables
			    = { width::b1, width::b32, width::b32, width::b64, width::b64 };
			ir::module result;
			result.kernels.push_back( std::move( entry ) );
			return result;
		}

		template <typename Operation>
		expression_id expression( ir::module& input, width type, Operation operation )
		{
			auto& expressions = input.kernels.front().expressions;
			const expression_id id{ static_cast<std::uint32_t>( expressions.size() ) };
			expressions.push_back( { type, std::move( operation ) } );
			return id;
		}

		template <typename Operation>
		void append( ir::module& input, Operation operation,
		    std::optional<predicate_guard> guard = std::nullopt )
		{
			input.kernels.front().statements.push_back(
			    { guard, std::move( operation ) } );
		}

		void expect_contains( std::string_view output, std::string_view expected )
		{
			EXPECT_NE( output.find( expected ), std::string_view::npos )
			    << expected << "\nin:\n"
			    << output;
		}

		void expect_name_error( const ir::module& input, source_span span )
		{
			const auto output = emit_cuda( input );
			ASSERT_FALSE( output );
			EXPECT_EQ( output.error().span.offset, span.offset );
			EXPECT_EQ( output.error().span.length, span.length );
			EXPECT_EQ( output.error().message,
			    "entry name cannot be represented as a non-reserved CUDA C++ "
			    "identifier" );
		}

		TEST( CudaEmitter, EmitsSignatureAndValueInitializedDeclarationsBeforeStatements )
		{
			auto input = sample();
			append( input, return_statement{} );
			const auto output = emit_cuda( input );
			ASSERT_TRUE( output ) << output.error().message;
			EXPECT_EQ( *output,
			    "#include <cstdint>\n\n"
			    "extern \"C\" __global__ void kernel(std::uint32_t kd_p0, "
			    "std::uint64_t kd_p1)\n"
			    "{\n"
			    "    bool kd_r0{};\n"
			    "    std::uint32_t kd_r1{};\n"
			    "    std::uint32_t kd_r2{};\n"
			    "    std::uint64_t kd_r3{};\n"
			    "    std::uint64_t kd_r4{};\n\n"
			    "    return;\n"
			    "}\n" );
		}

		TEST( CudaEmitter, UsesBlankLinesOnlyAfterDeclarationsAndBetweenKernels )
		{
			ir::module input;
			kernel empty;
			empty.name = "empty";
			input.kernels.push_back( empty );
			kernel no_variables;
			no_variables.name = "no_variables";
			no_variables.parameters = { scalar( width::b64 ) };
			no_variables.statements = { { {}, return_statement{} } };
			input.kernels.push_back( no_variables );
			kernel no_parameters;
			no_parameters.name = "no_parameters";
			no_parameters.variables = { width::b32 };
			no_parameters.statements = { { {}, return_statement{} } };
			input.kernels.push_back( no_parameters );
			kernel no_declarations;
			no_declarations.name = "no_declarations";
			no_declarations.statements = { { {}, return_statement{} } };
			input.kernels.push_back( no_declarations );
			const auto output = emit_cuda( input );
			ASSERT_TRUE( output ) << output.error().message;
			EXPECT_EQ( *output,
			    "#include <cstdint>\n\n"
			    "extern \"C\" __global__ void empty()\n{\n}\n\n"
			    "extern \"C\" __global__ void no_variables(std::uint64_t kd_p0)\n"
			    "{\n    return;\n}\n\n"
			    "extern \"C\" __global__ void no_parameters()\n"
			    "{\n    std::uint32_t kd_r0{};\n\n    return;\n}\n\n"
			    "extern \"C\" __global__ void no_declarations()\n{\n    return;\n}\n" );
		}

		TEST( CudaEmitter, PrintsEmptyModulesWithoutAddingEntryPolicy )
		{
			const auto output = emit_cuda( ir::module{} );
			ASSERT_TRUE( output ) << output.error().message;
			EXPECT_EQ( *output, "#include <cstdint>\n" );
		}

		TEST( CudaEmitter, ReadsVariablesAndParametersWithoutIdentityCasts )
		{
			auto input = sample();
			append( input,
			    assign{
			        { 0 }, expression( input, width::b1, variable_read{ { 0 } } ) } );
			append( input,
			    assign{
			        { 1 }, expression( input, width::b32, variable_read{ { 2 } } ) } );
			append( input,
			    assign{
			        { 3 }, expression( input, width::b64, variable_read{ { 4 } } ) } );
			append( input,
			    assign{
			        { 1 }, expression( input, width::b32, parameter_read{ { 0 } } ) } );
			append( input,
			    assign{
			        { 3 }, expression( input, width::b64, parameter_read{ { 1 } } ) } );
			const auto output = emit_cuda( input );
			ASSERT_TRUE( output ) << output.error().message;
			expect_contains( *output,
			    "    kd_r0 = kd_r0;\n"
			    "    kd_r1 = kd_r2;\n"
			    "    kd_r3 = kd_r4;\n"
			    "    kd_r1 = kd_p0;\n"
			    "    kd_r3 = kd_p1;\n" );
		}

		TEST( CudaEmitter, SpellsBooleanAndUnsignedConstantsIncludingMaximumValues )
		{
			auto input = sample();
			append(
			    input, assign{ { 0 }, expression( input, width::b1, constant{ 0 } ) } );
			append(
			    input, assign{ { 0 }, expression( input, width::b1, constant{ 1 } ) } );
			append( input,
			    assign{ { 1 }, expression( input, width::b32, constant{ 0 } ) } );
			append( input,
			    assign{ { 1 },
			        expression( input, width::b32,
			            constant{ std::numeric_limits<std::uint32_t>::max() } ) } );
			append( input,
			    assign{ { 3 }, expression( input, width::b64, constant{ 0 } ) } );
			append( input,
			    assign{ { 3 },
			        expression( input, width::b64,
			            constant{ std::numeric_limits<std::uint64_t>::max() } ) } );
			const auto output = emit_cuda( input );
			ASSERT_TRUE( output ) << output.error().message;
			expect_contains( *output,
			    "    kd_r0 = false;\n"
			    "    kd_r0 = true;\n"
			    "    kd_r1 = std::uint32_t{0u};\n"
			    "    kd_r1 = std::uint32_t{4294967295u};\n"
			    "    kd_r3 = std::uint64_t{0ull};\n"
			    "    kd_r3 = std::uint64_t{18446744073709551615ull};\n" );
		}

		TEST( CudaEmitter, SpellsExplicitConversionsArithmeticAndShiftBoundaries )
		{
			auto input = sample();
			const auto narrow = expression( input, width::b32, variable_read{ { 1 } } );
			const auto wide = expression( input, width::b64, variable_read{ { 3 } } );
			const auto maximum
			    = expression( input, width::b32, constant{ 0xffff'ffff } );
			const auto extended
			    = expression( input, width::b64, zero_extend{ narrow } );
			const auto extended_maximum
			    = expression( input, width::b64, zero_extend{ maximum } );
			const auto truncated = expression( input, width::b32, truncate{ wide } );
			append( input, assign{ { 4 }, extended } );
			append( input, assign{ { 2 }, truncated } );
			append( input,
			    assign{ { 4 },
			        expression( input, width::b64, zero_extend{ truncated } ) } );
			append( input,
			    assign{ { 4 },
			        expression(
			            input, width::b64, multiply{ extended, extended_maximum } ) } );
			append( input,
			    assign{
			        { 2 }, expression( input, width::b32, add{ narrow, maximum } ) } );
			append( input,
			    assign{
			        { 4 }, expression( input, width::b64, add{ wide, extended } ) } );
			append( input,
			    assign{ { 2 },
			        expression( input, width::b32, multiply{ narrow, maximum } ) } );
			const auto zero_amount = expression( input, width::b32, constant{ 0 } );
			append( input,
			    assign{ { 4 },
			        expression(
			            input, width::b64, shift_left{ wide, zero_amount } ) } );
			const auto one = expression( input, width::b64, constant{ 1 } );
			const auto last_amount = expression( input, width::b32, constant{ 63 } );
			append( input,
			    assign{ { 4 },
			        expression( input, width::b64, shift_left{ one, last_amount } ) } );
			const auto output = emit_cuda( input );
			ASSERT_TRUE( output ) << output.error().message;
			expect_contains( *output,
			    "    kd_r4 = static_cast<std::uint64_t>(kd_r1);\n"
			    "    kd_r2 = static_cast<std::uint32_t>(kd_r3);\n"
			    "    kd_r4 = "
			    "static_cast<std::uint64_t>(static_cast<std::uint32_t>(kd_r3));\n"
			    "    kd_r4 = static_cast<std::uint64_t>(kd_r1) * "
			    "static_cast<std::uint64_t>(std::uint32_t{4294967295u});\n"
			    "    kd_r2 = kd_r1 + std::uint32_t{4294967295u};\n"
			    "    kd_r4 = kd_r3 + static_cast<std::uint64_t>(kd_r1);\n"
			    "    kd_r2 = kd_r1 * std::uint32_t{4294967295u};\n"
			    "    kd_r4 = kd_r3 << 0u;\n"
			    "    kd_r4 = std::uint64_t{1ull} << 63u;\n" );
		}

		TEST( CudaEmitter, SpellsAllComparisonRelationsAtBothOperandWidths )
		{
			constexpr std::array relations{ comparison::eq, comparison::ne,
			    comparison::ult, comparison::ule, comparison::ugt, comparison::uge,
			    comparison::slt, comparison::sle, comparison::sgt, comparison::sge };
			constexpr std::array<std::string_view, 10> symbols{ " == ", " != ", " < ",
			    " <= ", " > ", " >= ", " < ", " <= ", " > ", " >= " };
			for ( const auto type : { width::b32, width::b64 } )
			{
				for ( std::size_t index = 0; index < relations.size(); ++index )
				{
					SCOPED_TRACE( static_cast<unsigned>( type ) );
					SCOPED_TRACE( index );
					auto input = sample();
					const bool narrow = type == width::b32;
					const auto left = expression(
					    input, type, variable_read{ { narrow ? 1u : 3u } } );
					const auto right = expression(
					    input, type, variable_read{ { narrow ? 2u : 4u } } );
					append( input,
					    assign{ { 0 },
					        expression( input, width::b1,
					            compare{
					                relations[ index ], left, right } ) } );
					std::string left_text = narrow ? "kd_r1" : "kd_r3";
					std::string right_text = narrow ? "kd_r2" : "kd_r4";
					if ( index >= 6 )
					{
						const auto cast = narrow
						    ? "static_cast<std::int32_t>("
						    : "static_cast<std::int64_t>(";
						left_text = cast + left_text + ")";
						right_text = cast + right_text + ")";
					}
					const auto output = emit_cuda( input );
					ASSERT_TRUE( output ) << output.error().message;
					expect_contains( *output,
					    "    kd_r0 = " + left_text
					        + std::string( symbols[ index ] ) + right_text
					        + ";\n" );
				}
			}
		}

		TEST( CudaEmitter, SpellsSignedBoundaryLiteralsInComparisons )
		{
			auto input = sample();
			const auto sign = expression( input, width::b32, constant{ 0x8000'0000 } );
			const auto positive
			    = expression( input, width::b32, constant{ 0x7fff'ffff } );
			const auto maximum
			    = expression( input, width::b64, constant{ 0xffff'ffff'ffff'ffffULL } );
			const auto zero = expression( input, width::b64, constant{ 0 } );
			append( input,
			    assign{ { 0 },
			        expression( input, width::b1,
			            compare{ comparison::slt, sign, positive } ) } );
			append( input,
			    assign{ { 0 },
			        expression( input, width::b1,
			            compare{ comparison::slt, maximum, zero } ) } );
			const auto output = emit_cuda( input );
			ASSERT_TRUE( output ) << output.error().message;
			expect_contains( *output,
			    "    kd_r0 = (-2147483647 - 1) < 2147483647;\n"
			    "    kd_r0 = -1ll < 0ll;\n" );
		}

		TEST( CudaEmitter, MapsEveryBuiltinComponent )
		{
			constexpr std::array kinds{ builtin::thread_index, builtin::block_dimension,
			    builtin::block_index, builtin::grid_dimension };
			constexpr std::array components{ dimension::x, dimension::y, dimension::z };
			constexpr std::array<std::string_view, 4> objects{
			    "threadIdx", "blockDim", "blockIdx", "gridDim" };
			constexpr std::array<std::string_view, 3> members{ "x", "y", "z" };
			for ( std::size_t kind = 0; kind < kinds.size(); ++kind )
			{
				for ( std::size_t component = 0; component < components.size();
				    ++component )
				{
					auto input = sample();
					append( input,
					    assign{ { 1 },
					        expression( input, width::b32,
					            builtin_read{ kinds[ kind ],
					                components[ component ] } ) } );
					const auto output = emit_cuda( input );
					ASSERT_TRUE( output ) << output.error().message;
					expect_contains( *output,
					    "    kd_r1 = " + std::string( objects[ kind ] ) + "."
					        + std::string( members[ component ] ) + ";\n" );
				}
			}
		}

		TEST( CudaEmitter, ParenthesizesCompoundArithmeticAndComparisonOperands )
		{
			auto input = sample();
			const auto a = expression( input, width::b64, variable_read{ { 3 } } );
			const auto b = expression( input, width::b64, variable_read{ { 4 } } );
			const auto c = expression( input, width::b64, parameter_read{ { 1 } } );
			const auto sum = expression( input, width::b64, add{ a, b } );
			const auto other_sum = expression( input, width::b64, add{ b, c } );
			const auto product = expression( input, width::b64, multiply{ sum, c } );
			const auto amount = expression( input, width::b32, constant{ 2 } );
			const auto shifted
			    = expression( input, width::b64, shift_left{ sum, amount } );
			append( input, assign{ { 3 }, product } );
			append( input, assign{ { 3 }, shifted } );
			append( input,
			    assign{
			        { 3 }, expression( input, width::b64, add{ product, shifted } ) } );
			append( input,
			    assign{ { 3 },
			        expression( input, width::b64, multiply{ c, other_sum } ) } );
			append( input,
			    assign{
			        { 3 }, expression( input, width::b64, add{ sum, other_sum } ) } );
			append( input,
			    assign{ { 0 },
			        expression( input, width::b1,
			            compare{ comparison::eq, sum, other_sum } ) } );
			append( input,
			    assign{ { 0 },
			        expression( input, width::b1,
			            compare{ comparison::slt, sum, other_sum } ) } );
			append( input,
			    assign{ { 1 }, expression( input, width::b32, truncate{ sum } ) } );
			const auto output = emit_cuda( input );
			ASSERT_TRUE( output ) << output.error().message;
			expect_contains( *output,
			    "    kd_r3 = (kd_r3 + kd_r4) * kd_p1;\n"
			    "    kd_r3 = (kd_r3 + kd_r4) << 2u;\n"
			    "    kd_r3 = ((kd_r3 + kd_r4) * kd_p1) + ((kd_r3 + kd_r4) << 2u);\n"
			    "    kd_r3 = kd_p1 * (kd_r4 + kd_p1);\n"
			    "    kd_r3 = (kd_r3 + kd_r4) + (kd_r4 + kd_p1);\n"
			    "    kd_r0 = (kd_r3 + kd_r4) == (kd_r4 + kd_p1);\n"
			    "    kd_r0 = static_cast<std::int64_t>(kd_r3 + kd_r4) < "
			    "static_cast<std::int64_t>(kd_r4 + kd_p1);\n"
			    "    kd_r1 = static_cast<std::uint32_t>(kd_r3 + kd_r4);\n" );
		}

		TEST( CudaEmitter, SpellsLoadsStoresAndAddressConversionsWithoutIdentityCasts )
		{
			auto input = sample();
			const auto generic
			    = expression( input, width::b64, parameter_read{ { 1 } } );
			const auto converted = expression(
			    input, width::b64, generic_to_space{ address_space::global, generic } );
			const auto address
			    = expression( input, width::b64, variable_read{ { 3 } } );
			const auto loaded = expression(
			    input, width::b32, load{ address_space::global, address } );
			const auto value = expression( input, width::b32, variable_read{ { 1 } } );
			append( input, assign{ { 3 }, converted } );
			append( input, assign{ { 1 }, loaded } );
			append( input,
			    assign{
			        { 4 }, expression( input, width::b64, zero_extend{ loaded } ) } );
			append( input, store{ address_space::global, address, value } );
			append( input,
			    store{ address_space::global, address,
			        expression( input, width::b32, truncate{ generic } ) } );
			append( input,
			    assign{
			        { 2 }, expression( input, width::b32, add{ loaded, value } ) } );
			append( input,
			    assign{ { 4 },
			        expression( input, width::b64, add{ converted, address } ) } );
			const auto output = emit_cuda( input );
			ASSERT_TRUE( output ) << output.error().message;
			expect_contains( *output,
			    "    kd_r3 = static_cast<std::uint64_t>(__cvta_generic_to_global("
			    "reinterpret_cast<const void*>(kd_p1)));\n"
			    "    kd_r1 = *static_cast<const "
			    "std::uint32_t*>(__cvta_global_to_generic(kd_r3));\n"
			    "    kd_r4 = static_cast<std::uint64_t>(*static_cast<const "
			    "std::uint32_t*>("
			    "__cvta_global_to_generic(kd_r3)));\n"
			    "    *static_cast<std::uint32_t*>(__cvta_global_to_generic(kd_r3)) = "
			    "kd_r1;\n"
			    "    *static_cast<std::uint32_t*>(__cvta_global_to_generic(kd_r3)) = "
			    "static_cast<std::uint32_t>(kd_p1);\n"
			    "    kd_r2 = *static_cast<const "
			    "std::uint32_t*>(__cvta_global_to_generic(kd_r3)) + kd_r1;\n"
			    "    kd_r4 = static_cast<std::uint64_t>(__cvta_generic_to_global("
			    "reinterpret_cast<const void*>(kd_p1))) + kd_r3;\n" );
		}

		TEST( CudaEmitter, PrintsGuardsOnEveryNonLabelStatementAndColumnZeroLabelAliases )
		{
			auto input = sample();
			input.kernels.front().parameters.clear();
			input.kernels.front().variables = { width::b1, width::b32, width::b64 };
			const auto value = expression( input, width::b32, variable_read{ { 1 } } );
			const auto address
			    = expression( input, width::b64, variable_read{ { 2 } } );
			append( input, label{ { 1 } } );
			append( input, branch{ { 0 } }, predicate_guard{ { 0 }, false } );
			append( input, branch{ { 1 } }, predicate_guard{ { 0 }, true } );
			append( input, assign{ { 1 }, value }, predicate_guard{ { 0 }, false } );
			append( input, store{ address_space::global, address, value },
			    predicate_guard{ { 0 }, true } );
			append( input, return_statement{}, predicate_guard{ { 0 }, false } );
			append( input, return_statement{}, predicate_guard{ { 0 }, true } );
			append( input, branch{ { 2 } } );
			append( input, return_statement{} );
			append( input, label{ { 0 } } );
			append( input, label{ { 2 } } );
			const auto output = emit_cuda( input );
			ASSERT_TRUE( output ) << output.error().message;
			EXPECT_EQ( *output,
			    "#include <cstdint>\n\n"
			    "extern \"C\" __global__ void kernel()\n"
			    "{\n"
			    "    bool kd_r0{};\n"
			    "    std::uint32_t kd_r1{};\n"
			    "    std::uint64_t kd_r2{};\n\n"
			    "kd_l1:;\n"
			    "    if (kd_r0) goto kd_l0;\n"
			    "    if (!kd_r0) goto kd_l1;\n"
			    "    if (kd_r0) kd_r1 = kd_r1;\n"
			    "    if (!kd_r0) "
			    "*static_cast<std::uint32_t*>(__cvta_global_to_generic(kd_r2)) = "
			    "kd_r1;\n"
			    "    if (kd_r0) return;\n"
			    "    if (!kd_r0) return;\n"
			    "    goto kd_l2;\n"
			    "    return;\n"
			    "kd_l0:;\n"
			    "kd_l2:;\n"
			    "}\n" );
		}

		TEST( CudaEmitter, AvoidsModuleWideNameCollisionsDeterministicallyWithLfOnly )
		{
			auto input = sample();
			input.kernels.front().name = "kd_r0";
			append( input,
			    assign{
			        { 1 }, expression( input, width::b32, parameter_read{ { 0 } } ) } );
			append( input, branch{ { 0 } }, predicate_guard{ { 0 }, false } );
			append( input, label{ { 0 } } );
			append( input, return_statement{} );
			auto second = input.kernels.front();
			second.name = "kdx_p0";
			input.kernels.push_back( std::move( second ) );
			const auto output = emit_cuda( input );
			ASSERT_TRUE( output ) << output.error().message;
			expect_contains(
			    *output, "void kd_r0(std::uint32_t kdxx_p0, std::uint64_t kdxx_p1)" );
			expect_contains( *output,
			    "}\n\nextern \"C\" __global__ void kdx_p0("
			    "std::uint32_t kdxx_p0, std::uint64_t kdxx_p1)" );
			expect_contains( *output, "    bool kdxx_r0{};\n" );
			expect_contains( *output,
			    "    kdxx_r1 = kdxx_p0;\n"
			    "    if (kdxx_r0) goto kdxx_l0;\n"
			    "kdxx_l0:;\n" );
			EXPECT_EQ( output->find( '\r' ), std::string::npos );
			const auto repeated = emit_cuda( input );
			ASSERT_TRUE( repeated );
			EXPECT_EQ( *repeated, *output );
		}

		TEST( CudaEmitter, RejectsUnrepresentableAndReservedEntryNamesAtTheName )
		{
			for ( const std::string_view name :
			    { "", "1kernel", "$kernel", "a.b", "a-b", "a b", "a\nb", "\xc3\xa9",
			        "_kernel", "a__b", "class", "and", "thread_local",
			        "reinterpret_cast", "threadIdx", "blockIdx", "blockDim", "gridDim",
			        "warpSize", "std", "__global__", "__cvta_global_to_generic",
			        "uint32_t", "int_fast64_t", "UINT64_C", "INT32_MAX", "size_t",
			        "dim3", "uint3", "float4" } )
			{
				SCOPED_TRACE( name );
				auto input = sample();
				input.kernels.front().name = name;
				expect_name_error( input, { 20, 6 } );
			}
		}

		TEST( CudaEmitter, PreservesOrdinaryEntryNamesWithoutRewriting )
		{
			for ( const std::string_view name : { "A", "kernel_42", "vector_add_u32",
			          "threadIdx_copy", "uint32_value" } )
			{
				auto input = sample();
				input.kernels.front().name = name;
				const auto output = emit_cuda( input );
				ASSERT_TRUE( output ) << output.error().message;
				expect_contains( *output, "void " + std::string( name ) + "(" );
			}
		}

		TEST( CudaEmitter, KeepsMangledSymbolsThroughMatchingParameterTypes )
		{
			auto input = sample();
			input.kernels.front().name = "_Z14lineinfo_callsjPKj";
			append( input, return_statement{} );
			const auto output = emit_cuda( input );
			ASSERT_TRUE( output ) << output.error().message;
			expect_contains( *output,
			    "\n__global__ void lineinfo_calls(unsigned int kd_a0, unsigned int "
			    "const* "
			    "kd_a1)\n{\n"
			    "    const std::uint32_t kd_p0 = static_cast<std::uint32_t>(kd_a0);\n"
			    "    const std::uint64_t kd_p1 = "
			    "reinterpret_cast<std::uint64_t>(kd_a1);\n" );
			EXPECT_EQ( output->find( "extern" ), std::string::npos );
			const std::array<std::pair<std::string_view, std::string_view>, 4> exact{ {
			    { "_Z1kjPVKiPPS0_",
			        "unsigned int kd_a0, int volatile const* kd_a1, "
			        "int volatile const*** kd_a2" },
			    { "_Z1kiPrPv", "int kd_a0, void* __restrict__* kd_a1" },
			    { "_Z1khPhS_",
			        "unsigned char kd_a0, unsigned char* kd_a1, unsigned char* "
			        "kd_a2" },
			    { "_Z1ksPKjS0_",
			        "short kd_a0, unsigned int const* kd_a1, unsigned int const* "
			        "kd_a2" },
			} };
			for ( const auto& [ name, parameters ] : exact )
			{
				SCOPED_TRACE( name );
				auto typed = sample();
				typed.kernels.front().name = name;
				typed.kernels.front().parameters
				    = { scalar( width::b32 ), scalar( width::b64 ) };
				if ( name.starts_with( "_Z1kh" ) )
				{
					typed.kernels.front().parameters.front()
					    = scalar( width::b8 );
				}
				else if ( name.starts_with( "_Z1ks" ) )
				{
					typed.kernels.front().parameters.front()
					    = scalar( width::b16 );
				}
				if ( std::string_view( parameters ).find( "kd_a2" )
				    != std::string_view::npos )
				{
					typed.kernels.front().parameters.push_back(
					    scalar( width::b64 ) );
				}
				const auto emitted = emit_cuda( typed );
				ASSERT_TRUE( emitted ) << emitted.error().message;
				expect_contains( *emitted,
				    "__global__ void k(" + std::string( parameters ) + ")\n" );
			}
		}

		TEST( CudaEmitter, GivesInexactMangledKernelsGeneratedNamesWithTheSymbolInAComment )
		{
			// Non-canonical substitutions, data-model-dependent `long`, bool, mismatched
			// widths, nested names, and names clashing with other kernels or variables.
			for ( const std::string_view name : { "_Z6kernelPjPj", "_Z6kernelmm",
			          "_Z6kernelbm", "_Z6kerneljj", "_ZN2ns6kernelEjy", "_Z6kernel",
			          "_Z0jy", "_Z9kernelxjy", "_Z6kerneljy" } )
			{
				SCOPED_TRACE( name );
				auto input = sample();
				input.kernels.front().name = name;
				append( input, return_statement{} );
				auto other = input.kernels.front();
				other.name = "kernel";
				if ( name == "_Z6kerneljy" )
				{
					input.kernels.push_back( other );
				}
				const auto output = emit_cuda( input );
				ASSERT_TRUE( output ) << output.error().message;
				expect_contains( *output,
				    "// PTX entry " + std::string( name )
				        + "\n__global__ void kd_k0(std::uint32_t kd_p0, "
				          "std::uint64_t "
				          "kd_p1)\n" );
			}
			auto input = sample();
			input.kernels.front().name = "_Z6kerneljy";
			input.memory_variables.push_back(
			    { "kernel", address_space::global, 4, 4, false, {} } );
			const auto output = emit_cuda( input );
			ASSERT_TRUE( output ) << output.error().message;
			expect_contains(
			    *output, "// PTX entry _Z6kerneljy\n__global__ void kd_k0(" );
		}

		TEST( CudaEmitter, SpellsLaunchBoundsAndStandaloneRegisterLimits )
		{
			auto input = sample();
			input.kernels.front().max_threads = 256;
			input.kernels.front().min_blocks = 2;
			input.kernels.front().max_registers = 40;
			append( input, return_statement{} );
			auto output = emit_cuda( input );
			ASSERT_TRUE( output ) << output.error().message;
			expect_contains( *output,
			    "extern \"C\" __global__ void __launch_bounds__(256, 2) kernel(" );
			EXPECT_EQ( output->find( "__maxnreg__" ), std::string::npos );
			input.kernels.front().min_blocks.reset();
			output = emit_cuda( input );
			ASSERT_TRUE( output ) << output.error().message;
			expect_contains(
			    *output, "__global__ void __launch_bounds__(256) kernel(" );
			input.kernels.front().max_threads.reset();
			output = emit_cuda( input );
			ASSERT_TRUE( output ) << output.error().message;
			expect_contains( *output, "__global__ void __maxnreg__(40) kernel(" );
		}

		TEST( CudaEmitter, RejectsInvalidLaterKernelWithoutReturningPartialOutput )
		{
			auto input = sample();
			append( input, return_statement{} );
			auto later = input.kernels.front();
			later.name = "class";
			later.name_span = { 100, 5 };
			input.kernels.push_back( std::move( later ) );
			expect_name_error( input, { 100, 5 } );
		}

		TEST( CudaEmitter, SpellsSmallTypesConstantsParametersAndMemory )
		{
			for ( const auto type : { width::b8, width::b16 } )
			{
				const std::string name
				    = type == width::b8 ? "std::uint8_t" : "std::uint16_t";
				const std::string maximum = type == width::b8 ? "255" : "65535";
				auto input = sample();
				input.kernels.front().parameters = { scalar( type ) };
				input.kernels.front().variables = { type, width::b64 };
				const auto parameter
				    = expression( input, type, parameter_read{ { 0 } } );
				const auto address
				    = expression( input, width::b64, variable_read{ { 1 } } );
				const auto loaded = expression(
				    input, type, load{ address_space::global, address } );
				append( input, assign{ { 0 }, parameter } );
				append( input,
				    assign{ { 0 }, expression( input, type, constant{ 0 } ) } );
				append( input,
				    assign{ { 0 },
				        expression( input, type,
				            constant{ type == width::b8 ? 255u : 65535u } ) } );
				append( input, assign{ { 0 }, loaded } );
				append( input, store{ address_space::global, address, parameter } );
				const auto output = emit_cuda( input );
				ASSERT_TRUE( output );
				expect_contains( *output, "void kernel(" + name + " kd_p0)" );
				expect_contains( *output, "    " + name + " kd_r0{};\n" );
				expect_contains( *output,
				    "    kd_r0 = kd_p0;\n"
				    "    kd_r0 = "
				        + name
				        + "{0u};\n"
				          "    kd_r0 = "
				        + name + "{" + maximum
				        + "u};\n"
				          "    kd_r0 = *static_cast<const "
				        + name
				        + "*>(__cvta_global_to_generic(kd_r1));\n"
				          "    *static_cast<"
				        + name + "*>(__cvta_global_to_generic(kd_r1)) = kd_p0;\n" );
			}
		}

		TEST( CudaEmitter, ComputesArithmeticAndBitwiseOperationsAtEveryIntegerWidth )
		{
			for ( const auto type : { width::b8, width::b16, width::b32, width::b64 } )
			{
				SCOPED_TRACE( bit_count( type ) );
				auto input = sample();
				input.kernels.front().variables = { type, type };
				const auto left = expression( input, type, variable_read{ { 0 } } );
				const auto right
				    = expression( input, type, variable_read{ { 1 } } );
				const std::array operations{
				    expression( input, type, add{ left, right } ),
				    expression( input, type, subtract{ left, right } ),
				    expression( input, type, multiply{ left, right } ),
				    expression( input, type, bitwise_and{ left, right } ),
				    expression( input, type, bitwise_or{ left, right } ),
				    expression( input, type, bitwise_xor{ left, right } ),
				    expression( input, type, bitwise_not{ left } ) };
				for ( const auto operation : operations )
				{
					append( input, assign{ { 0 }, operation } );
				}
				const auto output = emit_cuda( input );
				ASSERT_TRUE( output );
				const bool small = type == width::b8 || type == width::b16;
				const std::string cast = type == width::b8
				    ? "static_cast<std::uint8_t>("
				    : "static_cast<std::uint16_t>(";
				const std::string a
				    = small ? "static_cast<std::uint32_t>(kd_r0)" : "kd_r0";
				const std::string b
				    = small ? "static_cast<std::uint32_t>(kd_r1)" : "kd_r1";
				for ( const auto symbol :
				    { " + ", " - ", " * ", " & ", " | ", " ^ " } )
				{
					expect_contains( *output,
					    "    kd_r0 = " + ( small ? cast : "" ) + a + symbol + b
					        + ( small ? ")" : "" ) + ";\n" );
				}
				expect_contains( *output,
				    "    kd_r0 = " + ( small ? cast : "" ) + "~" + a
				        + ( small ? ")" : "" ) + ";\n" );
			}
		}

		TEST( CudaEmitter, KeepsPredicateBitwiseResultsBooleanIncludingNestedNot )
		{
			auto input = sample();
			input.kernels.front().variables = { width::b1, width::b1 };
			const auto a = expression( input, width::b1, variable_read{ { 0 } } );
			const auto b = expression( input, width::b1, variable_read{ { 1 } } );
			const auto conjunction
			    = expression( input, width::b1, bitwise_and{ a, b } );
			const auto disjunction = expression( input, width::b1, bitwise_or{ a, b } );
			const auto exclusive = expression( input, width::b1, bitwise_xor{ a, b } );
			const auto inverse = expression( input, width::b1, bitwise_not{ a } );
			for ( const auto value : { conjunction, disjunction, exclusive, inverse,
			          expression( input, width::b1, bitwise_not{ exclusive } ) } )
			{
				append( input, assign{ { 0 }, value } );
			}
			const auto output = emit_cuda( input );
			ASSERT_TRUE( output );
			expect_contains( *output,
			    "    kd_r0 = static_cast<bool>(kd_r0 & kd_r1);\n"
			    "    kd_r0 = static_cast<bool>(kd_r0 | kd_r1);\n"
			    "    kd_r0 = static_cast<bool>(kd_r0 ^ kd_r1);\n"
			    "    kd_r0 = !kd_r0;\n"
			    "    kd_r0 = !(static_cast<bool>(kd_r0 ^ kd_r1));\n" );
		}

		TEST( CudaEmitter, SpellsHighProductsAtEverySupportedWidth )
		{
			constexpr std::array types{ width::b16, width::b32, width::b64 };
			constexpr std::array<std::string_view, 3> products{
			    "static_cast<std::uint16_t>((static_cast<std::uint32_t>(kd_r0) * "
			    "static_cast<std::uint32_t>(kd_r1)) >> 16u)",
			    "static_cast<std::uint32_t>((static_cast<std::uint64_t>(kd_r0) * "
			    "static_cast<std::uint64_t>(kd_r1)) >> 32u)",
			    "__umul64hi(kd_r0, kd_r1)" };
			for ( std::size_t index = 0; index < types.size(); ++index )
			{
				auto input = sample();
				input.kernels.front().variables
				    = { types[ index ], types[ index ] };
				const auto a
				    = expression( input, types[ index ], variable_read{ { 0 } } );
				const auto b
				    = expression( input, types[ index ], variable_read{ { 1 } } );
				append( input,
				    assign{ { 0 },
				        expression(
				            input, types[ index ], multiply_high{ a, b } ) } );
				const auto output = emit_cuda( input );
				ASSERT_TRUE( output );
				expect_contains( *output,
				    "    kd_r0 = " + std::string( products[ index ] ) + ";\n" );
			}
		}

		TEST( CudaEmitter, SpellsAllWideningAndNarrowingConversionsWithUnsignedArithmetic )
		{
			constexpr std::array types{ width::b8, width::b16, width::b32, width::b64 };
			constexpr std::array<std::string_view, 4> names{
			    "std::uint8_t", "std::uint16_t", "std::uint32_t", "std::uint64_t" };
			constexpr std::array<std::string_view, 3> biases{
			    "128", "32768", "2147483648" };
			for ( std::size_t source = 0; source < types.size(); ++source )
			{
				for ( std::size_t destination = source + 1;
				    destination < types.size(); ++destination )
				{
					auto input = sample();
					input.kernels.front().variables
					    = { types[ source ], types[ destination ] };
					const auto a = expression(
					    input, types[ source ], variable_read{ { 0 } } );
					const auto b = expression(
					    input, types[ destination ], variable_read{ { 1 } } );
					append( input,
					    assign{ { 1 },
					        expression( input, types[ destination ],
					            sign_extend{ a } ) } );
					append( input,
					    assign{ { 1 },
					        expression( input, types[ destination ],
					            zero_extend{ a } ) } );
					append( input,
					    assign{ { 0 },
					        expression(
					            input, types[ source ], truncate{ b } ) } );
					const auto output = emit_cuda( input );
					ASSERT_TRUE( output );
					const std::string computation
					    = destination == 3 ? "std::uint64_t" : "std::uint32_t";
					const std::string bias = computation + "{"
					    + std::string( biases[ source ] )
					    + ( destination == 3 ? "ull}" : "u}" );
					expect_contains( *output,
					    "    kd_r1 = static_cast<"
					        + std::string( names[ destination ] )
					        + ">((static_cast<" + computation + ">(kd_r0) ^ "
					        + bias + ") - " + bias
					        + ");\n"
					          "    kd_r1 = static_cast<"
					        + std::string( names[ destination ] )
					        + ">(kd_r0);\n"
					          "    kd_r0 = static_cast<"
					        + std::string( names[ source ] ) + ">(kd_r1);\n" );
				}
			}
		}

		TEST( CudaEmitter, ClampsLogicalShiftConstantsAndExpressionAmountsAtEveryWidth )
		{
			for ( const auto type : { width::b8, width::b16, width::b32, width::b64 } )
			{
				const auto bits = bit_count( type );
				const std::string name
				    = "std::uint" + std::to_string( bits ) + "_t";
				const bool small = bits < 32;
				const std::string a
				    = small ? "static_cast<std::uint32_t>(kd_r0)" : "kd_r0";
				for ( const bool left : { false, true } )
				{
					auto input = sample();
					input.kernels.front().variables = { type, width::b32 };
					const auto value
					    = expression( input, type, variable_read{ { 0 } } );
					const auto variable_amount = expression(
					    input, width::b32, variable_read{ { 1 } } );
					const auto one
					    = expression( input, width::b32, constant{ 1 } );
					const auto sum_amount = expression(
					    input, width::b32, add{ variable_amount, one } );
					for ( const auto count :
					    { 0u, bits - 1, bits, bits + 1, 0xffff'ffffu } )
					{
						const auto amount = expression(
						    input, width::b32, constant{ count } );
						const auto shifted = left
						    ? expression(
						          input, type, shift_left{ value, amount } )
						    : expression( input, type,
						          shift_right_logical{ value, amount } );
						append( input, assign{ { 0 }, shifted } );
					}
					for ( const auto amount : { variable_amount, sum_amount } )
					{
						const auto shifted = left
						    ? expression(
						          input, type, shift_left{ value, amount } )
						    : expression( input, type,
						          shift_right_logical{ value, amount } );
						append( input, assign{ { 0 }, shifted } );
					}
					const auto output = emit_cuda( input );
					ASSERT_TRUE( output );
					const std::string symbol = left ? " << " : " >> ";
					for ( const auto count : { 0u, bits - 1 } )
					{
						expect_contains( *output,
						    "    kd_r0 = "
						        + ( small ? "static_cast<" + name + ">("
						                  : "" )
						        + a + symbol + std::to_string( count ) + "u"
						        + ( small ? ")" : "" ) + ";\n" );
					}
					const std::string zero = "    kd_r0 = " + name
					    + ( bits == 64 ? "{0ull};\n" : "{0u};\n" );
					expect_contains( *output, zero + zero + zero );
					for ( const std::string amount :
					    { "kd_r1", "(kd_r1 + std::uint32_t{1u})" } )
					{
						expect_contains( *output,
						    "    kd_r0 = "
						        + ( small ? "static_cast<" + name + ">("
						                  : "" )
						        + "(" + amount + " < "
						        + std::to_string( bits ) + "u ? " + a
						        + symbol + amount
						        + ( bits == 64 ? " : 0ull)" : " : 0u)" )
						        + ( small ? ")" : "" ) + ";\n" );
					}
				}
			}
		}

		TEST( CudaEmitter, UsesUnsignedClampedArithmeticShiftHelpersAtEveryWidth )
		{
			for ( const auto type : { width::b8, width::b16, width::b32, width::b64 } )
			{
				const auto bits = bit_count( type );
				const std::string name
				    = "std::uint" + std::to_string( bits ) + "_t";
				const std::string computation
				    = bits == 64 ? "std::uint64_t" : "std::uint32_t";
				const std::string suffix = bits == 64 ? "ull" : "u";
				auto input = sample();
				input.kernels.front().variables = { type, width::b32 };
				const auto value
				    = expression( input, type, variable_read{ { 0 } } );
				const auto amount
				    = expression( input, width::b32, variable_read{ { 1 } } );
				append( input,
				    assign{ { 0 },
				        expression( input, type,
				            shift_right_arithmetic{ value, amount } ) } );
				for ( const auto count :
				    { 0u, bits - 1, bits, bits + 1, 0xffff'ffffu } )
				{
					const auto immediate
					    = expression( input, width::b32, constant{ count } );
					append( input,
					    assign{ { 0 },
					        expression( input, type,
					            shift_right_arithmetic{
					                value, immediate } ) } );
				}
				const auto output = emit_cuda( input );
				ASSERT_TRUE( output );
				const std::string helper = "kd_sar" + std::to_string( bits );
				expect_contains( *output,
				    "\nstatic __device__ inline " + name + " " + helper + "("
				        + computation + " x, std::uint32_t n)\n{\n    const "
				        + computation + " s = "
				        + ( bits < 32 ? "static_cast<" + name + ">(" : "" ) + "0"
				        + suffix + " - (x >> " + std::to_string( bits - 1 )
				        + ( bits < 32 ? "u));\n" : "u);\n" )
				        + "    return static_cast<" + name + ">(n < "
				        + std::to_string( bits )
				        + "u ? ((x ^ s) >> n) ^ s : s);\n}\n\nextern \"C\"" );
				expect_contains( *output,
				    "    kd_r0 = " + helper
				        + "(kd_r0, kd_r1);\n"
				          "    kd_r0 = "
				        + helper
				        + "(kd_r0, 0u);\n"
				          "    kd_r0 = "
				        + helper + "(kd_r0, " + std::to_string( bits - 1 )
				        + "u);\n" );
				const std::string clamped = "    kd_r0 = static_cast<" + name + ">("
				    + computation + "{0" + suffix + "} - ("
				    + ( bits < 32 ? "static_cast<std::uint32_t>(kd_r0)" : "kd_r0" )
				    + " >> " + std::to_string( bits - 1 ) + "u));\n";
				expect_contains( *output, clamped + clamped + clamped );
			}
		}

		TEST( CudaEmitter, EmitsOnlyUsedHelpersOnceBeforeKernelsWithCollisionFreeNames )
		{
			auto input = sample();
			input.kernels.front().name = "kd_sar32";
			const auto value = expression( input, width::b32, variable_read{ { 1 } } );
			const auto amount = expression( input, width::b32, constant{ 1 } );
			const auto shifted = expression(
			    input, width::b32, shift_right_arithmetic{ value, amount } );
			const auto unused = expression( input, width::b64, variable_read{ { 3 } } );
			expression( input, width::b64, shift_right_arithmetic{ unused, amount } );
			append( input, assign{ { 1 }, shifted } );
			append( input, assign{ { 2 }, shifted } );
			auto second = input.kernels.front();
			second.name = "second";
			input.kernels.push_back( std::move( second ) );
			const auto output = emit_cuda( input );
			const auto repeated = emit_cuda( input );
			ASSERT_TRUE( output );
			ASSERT_TRUE( repeated );
			EXPECT_EQ( *output, *repeated );
			EXPECT_EQ( output->find( '\r' ), std::string::npos );
			const std::string declaration
			    = "static __device__ inline std::uint32_t kdx_sar32(";
			const auto position = output->find( declaration );
			ASSERT_NE( position, std::string::npos );
			EXPECT_LT( position, output->find( "extern \"C\"" ) );
			EXPECT_EQ( output->find( declaration, position + 1 ), std::string::npos );
			EXPECT_EQ( output->find( "sar64" ), std::string::npos );
			expect_contains( *output, "    kdx_r1 = kdx_sar32(kdx_r1, 1u);\n" );
			input.kernels.front().statements.clear();
			input.kernels.pop_back();
			const auto no_helpers = emit_cuda( input );
			ASSERT_TRUE( no_helpers );
			EXPECT_EQ( no_helpers->find( "static __device__" ), std::string::npos );
		}

		TEST( CudaEmitter, SelectsAtEveryWidthAndConvertsGlobalAddressesToGeneric )
		{
			for ( const auto type :
			    { width::b1, width::b8, width::b16, width::b32, width::b64 } )
			{
				auto input = sample();
				input.kernels.front().variables = { type, type, width::b1 };
				const auto a = expression( input, type, variable_read{ { 0 } } );
				const auto b = expression( input, type, variable_read{ { 1 } } );
				const auto predicate
				    = expression( input, width::b1, variable_read{ { 2 } } );
				append( input,
				    assign{ { 0 },
				        expression( input, type, select{ predicate, a, b } ) } );
				const auto output = emit_cuda( input );
				ASSERT_TRUE( output );
				expect_contains(
				    *output, "    kd_r0 = (kd_r2 ? kd_r0 : kd_r1);\n" );
			}
			auto input = sample();
			const auto address
			    = expression( input, width::b64, variable_read{ { 3 } } );
			append( input,
			    assign{ { 4 },
			        expression( input, width::b64,
			            space_to_generic{ address_space::global, address } ) } );
			const auto output = emit_cuda( input );
			ASSERT_TRUE( output );
			expect_contains( *output,
			    "    kd_r4 = "
			    "reinterpret_cast<std::uint64_t>(__cvta_global_to_generic(kd_r3));\n" );
		}

		TEST( CudaEmitter, SpellsSmallSignedComparisonsAtOperandWidth )
		{
			for ( const auto type : { width::b8, width::b16 } )
			{
				auto input = sample();
				input.kernels.front().variables = { width::b1, type, type };
				const auto a = expression( input, type, variable_read{ { 1 } } );
				const auto b = expression( input, type, variable_read{ { 2 } } );
				append( input,
				    assign{ { 0 },
				        expression( input, width::b1,
				            compare{ comparison::slt, a, b } ) } );
				const auto output = emit_cuda( input );
				ASSERT_TRUE( output );
				const std::string signed_type
				    = type == width::b8 ? "std::int8_t" : "std::int16_t";
				expect_contains( *output,
				    "    kd_r0 = static_cast<" + signed_type + ">(kd_r1) < "
				        + "static_cast<" + signed_type + ">(kd_r2);\n" );
			}
		}

		TEST( CudaEmitter, ParenthesizesEveryNewCompoundOperand )
		{
			auto input = sample();
			const auto a = expression( input, width::b64, variable_read{ { 3 } } );
			const auto b = expression( input, width::b64, variable_read{ { 4 } } );
			const auto p = expression( input, width::b1, variable_read{ { 0 } } );
			const auto n = expression( input, width::b32, constant{ 1 } );
			const std::array compounds{
			    expression( input, width::b64, subtract{ a, b } ),
			    expression( input, width::b64, multiply_high{ a, b } ),
			    expression( input, width::b64, bitwise_and{ a, b } ),
			    expression( input, width::b64, bitwise_or{ a, b } ),
			    expression( input, width::b64, bitwise_xor{ a, b } ),
			    expression( input, width::b64, bitwise_not{ a } ),
			    expression( input, width::b64, shift_right_logical{ a, n } ),
			    expression( input, width::b64, shift_right_arithmetic{ a, n } ),
			    expression( input, width::b64, select{ p, a, b } ) };
			constexpr std::array<std::string_view, 9> texts{ "kd_r3 - kd_r4",
			    "__umul64hi(kd_r3, kd_r4)", "kd_r3 & kd_r4", "kd_r3 | kd_r4",
			    "kd_r3 ^ kd_r4", "~kd_r3", "kd_r3 >> 1u", "kd_sar64(kd_r3, 1u)",
			    "(kd_r0 ? kd_r3 : kd_r4)" };
			for ( const auto compound : compounds )
			{
				append( input,
				    assign{ { 3 },
				        expression(
				            input, width::b64, subtract{ a, compound } ) } );
				append( input,
				    assign{ { 3 },
				        expression(
				            input, width::b64, subtract{ compound, a } ) } );
			}
			const auto condition = expression( input, width::b1, bitwise_not{ p } );
			const auto selected = expression( input, width::b64,
			    select{ condition, compounds.front(), compounds.back() } );
			append( input, assign{ { 3 }, selected } );
			const auto output = emit_cuda( input );
			ASSERT_TRUE( output );
			for ( const auto text : texts )
			{
				expect_contains( *output,
				    "    kd_r3 = kd_r3 - (" + std::string( text )
				        + ");\n"
				          "    kd_r3 = ("
				        + std::string( text ) + ") - kd_r3;\n" );
			}
			expect_contains( *output,
			    "    kd_r3 = ((!kd_r0) ? (kd_r3 - kd_r4) : ((kd_r0 ? kd_r3 : "
			    "kd_r4)));\n" );
		}

		TEST( CudaEmitter, MatchesCompilerFixtureGoldensThroughParseLiftAndEmit )
		{
			const auto directory = std::filesystem::path( KERNELDEC_FIXTURE_DIR );
			for ( const std::string fixture :
			    { "vector_add_u32", "block_reduce_mix", "lineinfo_calls",
			        "struct_params", "struct_calls", "cutlass_mma", "cub_block_scan",
			        "thrust_transform", "triton_masked", "loop_shapes" } )
			{
				SCOPED_TRACE( fixture );
				std::ifstream ptx_file(
				    directory / ( fixture + ".ptx" ), std::ios::binary );
				ASSERT_TRUE( ptx_file );
				const std::string text{ std::istreambuf_iterator<char>( ptx_file ),
				    std::istreambuf_iterator<char>() };
				const auto parsed = ptx::parse_module( text );
				ASSERT_TRUE( parsed ) << parsed.error().message;
				const auto lifted = ptx::lift( *parsed );
				ASSERT_TRUE( lifted ) << lifted.error().message;
				const auto output = emit_cuda( *lifted, { .readable = true } );
				ASSERT_TRUE( output ) << output.error().message;
				std::ifstream golden_file(
				    directory / ( fixture + ".decompiled.cu" ), std::ios::binary );
				ASSERT_TRUE( golden_file );
				const std::string golden{
				    std::istreambuf_iterator<char>( golden_file ),
				    std::istreambuf_iterator<char>() };
				EXPECT_EQ( *output, golden );
				EXPECT_EQ( output->find( '\r' ), std::string::npos );
			}
		}

		std::string readable( std::string_view registers, std::string_view body,
		    std::string_view target = "sm_80" )
		{
			const auto text = ".version 9.5\n.target " + std::string( target )
			    + "\n.address_size 64\n"
			      ".visible .entry kernel(.param .u64 out, .param .u32 n)\n{\n"
			    + std::string( registers ) + std::string( body ) + "}\n";
			const auto parsed = ptx::parse_module( text );
			EXPECT_TRUE( parsed ) << parsed.error().message;
			const auto lifted = ptx::lift( *parsed );
			EXPECT_TRUE( lifted ) << lifted.error().message;
			const auto output = emit_cuda( *lifted, { .readable = true } );
			EXPECT_TRUE( output ) << output.error().message;
			return output->substr( output->find( "{\n" ) );
		}

		constexpr std::string_view numbered_registers
		    = ".reg .pred %p<4>;\n.reg .b32 %r<8>;\n.reg .b64 %rd<4>;\n";

		TEST( CudaEmitter, ReadableFormKeepsLoadsBeforeBarriersAndFoldsThemOtherwise )
		{
			EXPECT_EQ(
			    readable( std::string( numbered_registers )
			            + ".shared .align 4 .b8 buffer[64];\n",
			        "mov.u32 %r1, %tid.x;\nshl.b32 %r2, %r1, 2;\n"
			        "mov.u32 %r3, buffer;\nadd.u32 %r4, %r3, %r2;\n"
			        "ld.shared.u32 %r5, [%r4];\nbar.sync 0;\n"
			        "st.shared.u32 [%r4+4], %r5;\nld.shared.u32 %r6, [%r4];\n"
			        "add.u32 %r7, %r6, 1;\nst.shared.u32 [%r4+8], %r7;\nret;\n" ),
			    "{\n    __shared__ alignas(4) std::uint8_t kd_s0[64];\n\n"
			    "    std::uint32_t r4 = "
			    "static_cast<std::uint32_t>(static_cast<std::uint64_t>("
			    "__cvta_generic_to_shared(kd_s0))) + (threadIdx.x << 2u);\n"
			    "    std::uint32_t r5 = *static_cast<const std::uint32_t*>("
			    "__cvta_shared_to_generic(static_cast<std::uint64_t>(r4)));\n"
			    "    __syncthreads();\n"
			    "    *static_cast<std::uint32_t*>(__cvta_shared_to_generic("
			    "static_cast<std::uint64_t>(r4) + 4u)) = r5;\n"
			    "    std::uint32_t r7 = *static_cast<const std::uint32_t*>("
			    "__cvta_shared_to_generic(static_cast<std::uint64_t>(r4))) + "
			    "1u;\n"
			    "    *static_cast<std::uint32_t*>(__cvta_shared_to_generic("
			    "static_cast<std::uint64_t>(r4) + 8u)) = r7;\n}\n" );
		}

		TEST( CudaEmitter, ReadableFormKeepsWideArithmeticAndDropsUnsignedIdentities )
		{
			const auto output = readable( numbered_registers,
			    "ld.param.u32 %r1, [n];\nmov.u32 %r2, 0;\nadd.u32 %r3, %r2, %r1;\n"
			    "mul.lo.u32 %r4, %r3, 1;\nshl.b32 %r5, %r4, 0;\n"
			    "mul.wide.u32 %rd1, %r5, 4;\nld.param.u64 %rd2, [out];\n"
			    "st.u64 [%rd2], %rd1;\nret;\n" );
			expect_contains( output, "static_cast<std::uint64_t>(kd_p1) * 4u" );
		}

		TEST( CudaEmitter, ReadableFormDropsOnlyMasksOutsideRetainedBits )
		{
			const auto output = readable( numbered_registers,
			    "ld.param.u32 %r1, [n];\ncvt.u64.u32 %rd1, %r1;\n"
			    "and.b64 %rd2, %rd1, 4294967295;\ncvt.u32.u64 %r2, %rd2;\n"
			    "and.b32 %r3, %r2, 255;\nld.param.u64 %rd3, [out];\n"
			    "st.u32 [%rd3], %r3;\nret;\n" );
			expect_contains( output, "kd_p1 & 255u" );
		}

		TEST( CudaEmitter, ReadableFormPreservesTruncationBeforeWidening )
		{
			const auto output = readable( numbered_registers,
			    "ld.param.u64 %rd1, [out];\ncvt.u32.u64 %r1, %rd1;\n"
			    "cvt.u64.u32 %rd2, %r1;\nst.u64 [%rd1], %rd2;\nret;\n" );
			expect_contains( output,
			    "static_cast<std::uint64_t>(static_cast<std::uint32_t>(kd_p0))" );
		}

		TEST( CudaEmitter, ReadableFormCombinesRepeatedLiteralsAtOperationWidth )
		{
			const auto output = readable( numbered_registers,
			    "mov.u32 %r1, 4294967295;\nadd.u32 %r2, %r1, %r1;\n"
			    "ld.param.u64 %rd1, [out];\nst.u32 [%rd1], %r2;\nret;\n" );
			expect_contains( output, "std::uint32_t{4294967294u}" );
		}

		TEST( CudaEmitter, ReadableFormRetainsLoadMultipliedByZero )
		{
			const auto output = readable( numbered_registers,
			    "ld.param.u64 %rd1, [out];\nld.u32 %r1, [%rd1];\n"
			    "mul.lo.u32 %r2, %r1, 0;\nst.u32 [%rd1+4], %r2;\nret;\n" );
			expect_contains( output, "*reinterpret_cast<const std::uint32_t*>" );
			expect_contains( output, " * 0u" );
		}

		TEST( CudaEmitter, ReadableFormDoesNotFoldValuesAGuardedWriteMayReplace )
		{
			EXPECT_EQ( readable( numbered_registers,
			               "ld.param.u32 %r1, [n];\nsetp.eq.u32 %p1, %r1, 3;\n"
			               "mov.u32 %r2, 5;\n@%p1 mov.u32 %r2, 7;\n"
			               "ld.param.u64 %rd1, [out];\ncvta.to.global.u64 %rd2, %rd1;\n"
			               "st.global.u32 [%rd2], %r2;\nret;\n" ),
			    "{\n    std::uint32_t r2 = std::uint32_t{5u};\n"
			    "    if (kd_p1 == 3u) r2 = std::uint32_t{7u};\n"
			    "    std::uint64_t rd2 = "
			    "static_cast<std::uint64_t>(__cvta_generic_to_global("
			    "reinterpret_cast<const void*>(kd_p0)));\n"
			    "    *static_cast<std::uint32_t*>(__cvta_global_to_generic(rd2)) = "
			    "r2;\n}\n" );
		}

		TEST( CudaEmitter, ReadableFormCombinesMatchingEntryAndBackEdgeConditions )
		{
			EXPECT_EQ( readable( numbered_registers,
			               "ld.param.u32 %r1, [n];\nmov.u32 %r2, 0;\n"
			               "setp.eq.u32 %p1, %r1, 0;\n@%p1 bra DONE;\nLOOP:\n"
			               "add.u32 %r2, %r2, %r1;\nsub.u32 %r1, %r1, 1;\n"
			               "setp.ne.u32 %p2, %r1, 0;\n@%p2 bra LOOP;\nDONE:\n"
			               "ld.param.u64 %rd1, [out];\ncvta.to.global.u64 %rd2, %rd1;\n"
			               "st.global.u32 [%rd2], %r2;\nret;\n" ),
			    "{\n    std::uint32_t r1 = kd_p1;\n    std::uint32_t r2 = "
			    "std::uint32_t{0u};\n"
			    "    while (r1 != 0u)\n    {\n"
			    "        r2 = r2 + r1;\n        r1 = r1 - 1u;\n    }\n"
			    "    std::uint64_t rd2 = "
			    "static_cast<std::uint64_t>(__cvta_generic_to_global("
			    "reinterpret_cast<const void*>(kd_p0)));\n"
			    "    *static_cast<std::uint32_t*>(__cvta_global_to_generic(rd2)) = "
			    "r2;\n}\n" );
		}

		TEST( CudaEmitter, ReadableFormScopesInductionVariablesToTheirUses )
		{
			const std::string body
			    = "ld.param.u32 %r3, [n];\nmov.u32 %r2, 0;\nmov.u32 %r1, 0;\n"
			      "setp.ge.u32 %p1, %r1, %r3;\n@%p1 bra DONE;\nLOOP:\n"
			      "add.u32 %r2, %r2, %r1;\nadd.u32 %r1, %r1, 1;\n"
			      "setp.lt.u32 %p2, %r1, %r3;\n@%p2 bra LOOP;\nDONE:\n"
			      "ld.param.u64 %rd1, [out];\n";
			const auto local = readable(
			    numbered_registers, body + "st.global.u32 [%rd1], %r2;\nret;\n" );
			EXPECT_TRUE( local.contains(
			    "for (std::uint32_t r1 = std::uint32_t{0u}; r1 < kd_p1; "
			    "++r1)\n    {\n        r2 = r2 + r1;\n    }" ) )
			    << local;

			const auto live = readable(
			    numbered_registers, body + "st.global.u32 [%rd1], %r1;\nret;\n" );
			EXPECT_TRUE( live.contains( "std::uint32_t r1{};\n    for (r1 = " ) )
			    << live;
			EXPECT_TRUE( live.contains( ") = r1;\n" ) ) << live;
		}

		TEST( CudaEmitter, ReadableFormKeepsDistinctSignedAndUnsignedLoopTests )
		{
			const auto text = readable( numbered_registers,
			    "ld.param.u32 %r1, [n];\nsetp.ge.s32 %p1, %r1, 4;\n"
			    "@%p1 bra DONE;\nLOOP:\nadd.u32 %r1, %r1, 1;\n"
			    "setp.lt.u32 %p2, %r1, 4;\n@%p2 bra LOOP;\nDONE:\n"
			    "ld.param.u64 %rd1, [out];\nst.global.u32 [%rd1], %r1;\nret;\n" );
			EXPECT_TRUE( text.contains( "        do\n" ) ) << text;
			EXPECT_TRUE( text.contains( "} while (r1 < 4u);" ) ) << text;
		}

		TEST( CudaEmitter, ReadableFormKeepsSeparateEntryAndLatchLoads )
		{
			const auto text = readable( numbered_registers,
			    "ld.param.u64 %rd1, [out];\nld.global.u32 %r1, [%rd1];\n"
			    "setp.eq.u32 %p1, %r1, 0;\n@%p1 bra DONE;\nLOOP:\n"
			    "st.global.u32 [%rd1], 0;\nld.global.u32 %r2, [%rd1+4];\n"
			    "setp.ne.u32 %p2, %r2, 0;\n@%p2 bra LOOP;\nDONE:\n"
			    "st.global.u32 [%rd1+8], 1;\nret;\n" );
			EXPECT_TRUE( text.contains( "        do\n" ) ) << text;
			const auto first = text.find( "*static_cast<const std::uint32_t*>" );
			ASSERT_NE( first, std::string::npos ) << text;
			const auto last
			    = text.find( "*static_cast<const std::uint32_t*>", first + 1 );
			ASSERT_NE( last, std::string::npos ) << text;
			EXPECT_LT( first, text.find( "        do\n" ) );
			EXPECT_GT( last, text.find( "        do\n" ) );
			EXPECT_EQ( text.find( "*static_cast<const std::uint32_t*>", last + 1 ),
			    std::string::npos );
		}

		TEST( CudaEmitter, ReadableFormRetainsMutableLoopPredicate )
		{
			const auto text = readable( numbered_registers,
			    "ld.param.u32 %r1, [n];\nsetp.ne.u32 %p1, %r1, 0;\n"
			    "@!%p1 bra DONE;\nLOOP:\nsub.u32 %r1, %r1, 1;\n"
			    "setp.ne.u32 %p1, %r1, 0;\n@%p1 bra LOOP;\nDONE:\n"
			    "ld.param.u64 %rd1, [out];\nst.global.u32 [%rd1], %r1;\nret;\n" );
			EXPECT_TRUE( text.contains( "bool p1 = r1 != 0u;\n"
			                            "    while (p1)\n" ) )
			    << text;
			EXPECT_TRUE( text.contains( "        p1 = r1 != 0u;\n    }" ) ) << text;
		}

		TEST( CudaEmitter, ReadableFormKeepsGotosForIrreducibleFlow )
		{
			EXPECT_EQ(
			    readable( numbered_registers,
			        "ld.param.u32 %r1, [n];\nmov.u32 %r2, 0;\n"
			        "setp.eq.u32 %p1, %r1, 0;\n@%p1 bra SECOND;\nFIRST:\n"
			        "add.u32 %r2, %r2, 1;\nsetp.lt.u32 %p2, %r2, 10;\n"
			        "@%p2 bra SECOND;\nbra DONE;\nSECOND:\nadd.u32 %r2, %r2, 2;\n"
			        "setp.lt.u32 %p3, %r2, 20;\n@%p3 bra FIRST;\nDONE:\n"
			        "ld.param.u64 %rd1, [out];\ncvta.to.global.u64 %rd2, %rd1;\n"
			        "st.global.u32 [%rd2], %r2;\nret;\n" ),
			    "{\n    std::uint32_t r2 = std::uint32_t{0u};\n"
			    "    if (kd_p1 == 0u)\n    {\nkd_l1:;\n"
			    "        r2 = r2 + 2u;\n"
			    "        if (r2 >= 20u) goto kd_l2;\n    }\n"
			    "    r2 = r2 + 1u;\n"
			    "    if (r2 < 10u) goto kd_l1;\nkd_l2:;\n"
			    "    std::uint64_t rd2 = "
			    "static_cast<std::uint64_t>(__cvta_generic_to_global("
			    "reinterpret_cast<const void*>(kd_p0)));\n"
			    "    *static_cast<std::uint32_t*>(__cvta_global_to_generic(rd2)) = "
			    "r2;\n}\n" );
		}

		TEST( CudaEmitter, ReadableFormNamesRegistersAfterPtxOnlyWithoutCollisions )
		{
			EXPECT_EQ(
			    readable( ".reg .b32 %sum, %kd_x, %max, %threadIdx, %count;\n"
			              ".reg .b64 %rd<4>;\n",
			        "ld.param.u32 %count, [n];\nadd.u32 %kd_x, %count, 3;\n"
			        "add.u32 %max, %kd_x, %kd_x;\nadd.u32 %threadIdx, %max, %max;\n"
			        "add.u32 %sum, %threadIdx, %threadIdx;\nadd.u32 %sum, %sum, %sum;\n"
			        "ld.param.u64 %rd1, [out];\ncvta.to.global.u64 %rd2, %rd1;\n"
			        "st.global.u32 [%rd2], %sum;\nret;\n" ),
			    "{\n    std::uint32_t kd_r1 = kd_p1 + 3u;\n"
			    "    std::uint32_t kd_r2 = kd_r1 + kd_r1;\n"
			    "    std::uint32_t kd_r3 = kd_r2 + kd_r2;\n"
			    "    std::uint32_t sum = kd_r3 + kd_r3;\n"
			    "    std::uint64_t rd2 = "
			    "static_cast<std::uint64_t>(__cvta_generic_to_global("
			    "reinterpret_cast<const void*>(kd_p0)));\n"
			    "    *static_cast<std::uint32_t*>(__cvta_global_to_generic(rd2)) = "
			    "sum + sum;\n}\n" );
		}

		// WGMMA reads its accumulator by name, outside the expression use count.
		TEST( CudaEmitter, ReadableFormKeepsAssignmentsToReadWriteAsmOperands )
		{
			const auto output = readable( ".reg .b32 %r<4>;\n.reg .s32 %s<4>;\n"
			                              ".reg .b64 %rd<2>;\n",
			    "ld.param.u32 %r1, [n];\nadd.s32 %s0, %r1, 1;\nmov.b32 %s1, 0;\n"
			    "mov.b32 %s2, 0;\nmov.b32 %s3, 0;\nmov.b32 %r2, %s0;\n"
			    "ld.param.u64 %rd1, [out];\n"
			    "wgmma.mma_async.sync.aligned.m64n8k256.s32.b1.b1.and.popc {%s0, %s1, "
			    "%s2, %s3}, %rd1, %rd1, 1;\n"
			    "st.global.u32 [%rd1], %r2;\nret;\n",
			    "sm_90a" );
			EXPECT_NE( output.find( "    std::uint32_t s0 = kd_p1 + 1u;\n"
			                        "    std::uint32_t s1 = std::uint32_t{0u};\n" ),
			    std::string::npos )
			    << output;
			EXPECT_NE(
			    output.find( "    std::uint32_t r2 = s0;\n    asm volatile(\"wgmma" ),
			    std::string::npos )
			    << output;
		}

		TEST( CudaEmitter, ReadableFormDeclaresForwardedStagedResultsBeforeAsm )
		{
			const auto parsed = ptx::parse_module(
			    ".version 9.5\n.target sm_80\n.address_size 64\n"
			    ".extern .func (.param .b32 value) step(.param .b32 x);\n"
			    ".visible .entry kernel(.param .u64 out, .param .u64 ptr, "
			    ".param .u32 n)\n{\n"
			    ".reg .b32 %input, %direct;\n.reg .b64 %dst, %target, %indirect;\n"
			    "ld.param.u64 %dst, [out];\nld.param.u32 %input, [n];\n"
			    "{\n.param .b32 arg;\n.param .b32 slot;\n"
			    "st.param.cg.b32 [arg], %input;\ncall (slot), step, (arg);\n"
			    "ld.param.b32 %direct, [slot];\n}\n"
			    "st.global.u32 [%dst], %direct;\n"
			    "ld.param.u64 %target, [ptr];\n"
			    "{\n.param .b32 arg;\n.param .b64 slot;\n"
			    "proto: .callprototype (.param .b64 _) _ (.param .b32 _);\n"
			    "st.param.b32 [arg], %input;\ncall (slot), %target, (arg), proto;\n"
			    "ld.param::func.cg.b64 %indirect, [slot];\n}\n"
			    "st.global.u64 [%dst+8], %indirect;\nret;\n}\n" );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			const auto lifted = ptx::lift( *parsed );
			ASSERT_TRUE( lifted ) << lifted.error().message;
			const auto output = emit_cuda( *lifted, { .readable = true } );
			ASSERT_TRUE( output ) << output.error().message;
			SCOPED_TRACE( *output );
			expect_contains(
			    *output, "    std::uint32_t direct{};\n    asm volatile(" );
			expect_contains( *output, R"("=r"(direct) : )" );
			expect_contains( *output, ", direct);\n" );
			expect_contains(
			    *output, "    std::uint64_t indirect{};\n    asm volatile(" );
			expect_contains( *output, R"("=l"(indirect) : )" );
			expect_contains( *output, ", indirect);\n" );
			EXPECT_FALSE( output->contains( "std::uint32_t asm" ) );
			EXPECT_FALSE( output->contains( "std::uint64_t asm" ) );
		}

		std::string emit_module( std::string_view declarations )
		{
			const auto text = ".version 9.5\n.target sm_80\n.address_size 64\n"
			    + std::string( declarations )
			    + ".visible .entry kernel(.param .u64 out)\n{\nret;\n}\n";
			const auto parsed = ptx::parse_module( text );
			EXPECT_TRUE( parsed ) << parsed.error().message;
			const auto lifted = ptx::lift( *parsed );
			EXPECT_TRUE( lifted ) << lifted.error().message;
			const auto output = emit_cuda( *lifted );
			EXPECT_TRUE( output ) << output.error().message;
			return *output;
		}

		TEST( CudaEmitter, MarshalsMixedExternalArraysWithoutCopyingTailPadding )
		{
			const auto output = emit_module(
			    ".extern .func (.param .align 1 .b8 retbuf[11]) mix_bytes("
			    ".param .align 4 .b8 a[12], .param .b32 key, .param .align 1 .b8 "
			    "b[3]);\n" );
			expect_contains( output, "#include <cstring>" );
			expect_contains(
			    output, "struct alignas(4) kd_b12_4\n{\n    std::uint8_t b[12];" );
			expect_contains(
			    output, "struct alignas(1) kd_b11_1\n{\n    std::uint8_t b[11];" );
			expect_contains( output,
			    "extern \"C\" __device__ kd_b11_1 mix_bytes(kd_b12_4, std::uint32_t, "
			    "kd_b3_1);\n"
			    "static __device__ kd_t64_32 kd_f0(std::uint64_t kd_p0, std::uint32_t "
			    "kd_p1, "
			    "std::uint32_t kd_p2, std::uint32_t kd_p3)\n{\n"
			    "    kd_b12_4 kd_a0;\n"
			    "    memcpy(kd_a0.b + 0, &kd_p0, 8);\n"
			    "    memcpy(kd_a0.b + 8, &kd_p1, 4);\n"
			    "    kd_b3_1 kd_a3;\n"
			    "    memcpy(kd_a3.b + 0, &kd_p3, 3);\n"
			    "    const auto kd_bytes = mix_bytes(kd_a0, kd_p2, kd_a3);\n"
			    "    kd_t64_32 kd_result{};\n"
			    "    memcpy(&kd_result.v0, kd_bytes.b + 0, 8);\n"
			    "    memcpy(&kd_result.v1, kd_bytes.b + 8, 3);\n"
			    "    return kd_result;\n}" );
		}

		TEST( CudaEmitter, BridgesAddressTakenLocalArraysWithoutCopyingTailPadding )
		{
			const auto output = emit_module(
			    ".func (.param .b8 r[11]) mix(.param .b8 a[11], .param .b32 key) "
			    "{ ret; }\n"
			    ".const .u64 selected = mix;\n" );
			expect_contains( output, "#include <cstring>" );
			expect_contains( output, "struct alignas(1) kd_b11_1" );
			expect_contains( output,
			    "static __device__ __noinline__ kd_b11_1 kd_abi0(kd_b11_1 kd_a0, "
			    "std::uint32_t kd_a1)" );
			expect_contains( output,
			    "selected[1] = { { reinterpret_cast<const void*>(&kd_abi0) } };" );
			expect_contains( output, "memcpy(&kd_p0, kd_a0.b + 0, 8);" );
			expect_contains(
			    output, "std::uint32_t kd_p1{};\n    memcpy(&kd_p1, kd_a0.b + 8, 3);" );
			expect_contains(
			    output, "const auto kd_result = kd_f0(kd_p0, kd_p1, kd_a1);" );
			expect_contains( output,
			    "memcpy(kd_bytes.b + 0, &kd_result.v0, 8);\n"
			    "    memcpy(kd_bytes.b + 8, &kd_result.v1, 3);\n"
			    "    return kd_bytes;" );
		}

		TEST( CudaEmitter, DispatchesMixedArrayTargetsThroughTheRuntimePointer )
		{
			const auto output = emit_module(
			    ".func inner(.param .align 16 .b8 a[16]) { ret; }\n"
			    ".extern .func send_bytes(.param .align 16 .b8 a[16]);\n"
			    ".global .u64 selected = inner;\n"
			    ".func dispatch() {\n.reg .b64 %target;\n"
			    ".param .align 16 .b8 arg[16];\n"
			    "proto: .callprototype _ (.param .align 16 .b8 _[16]);\n"
			    "list: .calltargets inner, send_bytes;\n"
			    "ld.global.u64 %target, [selected];\ncall %target, (arg), proto;\n"
			    "mov.u64 %target, send_bytes;\ncall %target, (arg), list;\n"
			    "mov.u64 %target, inner;\ncall %target, (arg), list;\nret;\n}\n" );
			expect_contains( output, "struct alignas(16) kd_b16_16" );
			expect_contains( output, "void kd_abi0(kd_b16_16 kd_a0)" );
			expect_contains( output, "void send_bytes(kd_b16_16);" );
			expect_contains( output,
			    "selected[1] = { { reinterpret_cast<const void*>(&kd_abi0) } };" );
			expect_contains( output, "kd_target(kd_a0);" );
			constexpr auto runtime = ")>(kd_r0), kd_r1, kd_r2);";
			const auto external = output.find(
			    "kd_r0 = reinterpret_cast<std::uint64_t>(&send_bytes);" );
			const auto local
			    = output.find( "kd_r0 = reinterpret_cast<std::uint64_t>(&kd_abi0);" );
			ASSERT_NE( local, std::string::npos ) << output;
			ASSERT_LT( external, local ) << output;
			EXPECT_LT( output.find( runtime ), external ) << output;
			EXPECT_LT( output.find( runtime, external ), local ) << output;
			EXPECT_NE( output.find( runtime, local ), std::string::npos ) << output;
		}

		TEST( CudaEmitter, OmitsNativeBridgesForDirectOnlyLocalArrays )
		{
			const auto output
			    = emit_module( ".func inner(.param .align 16 .b8 a[16]) { ret; }\n"
			                   ".func caller() { .param .align 16 .b8 arg[16]; "
			                   "call inner, (arg); ret; }\n" );
			expect_contains( output, "    kd_f0(kd_r0, kd_r1);" );
			EXPECT_FALSE( output.contains( "kd_b16_16" ) ) << output;
			EXPECT_FALSE( output.contains( "#include <cstring>" ) ) << output;
		}

		TEST( CudaEmitter, CallsAnExternalArrayPointerWithGuardedAndIgnoredResults )
		{
			const auto output = emit_module(
			    ".extern .func (.param .b8 r[11]) transform(.param .align 4 .b8 v[12], "
			    ".param .b32 key);\n"
			    ".const .u64 selected = transform;\n"
			    ".func dispatch(.param .b64 ptr) {\n"
			    ".reg .b64 %target; .reg .pred %p;\n"
			    ".param .align 4 .b8 arg[12]; .param .b8 out[11];\n"
			    "proto: .callprototype (.param .b8 _[11]) _ "
			    "(.param .align 4 .b8 _[12], .param .b32 _);\n"
			    "ld.param.b64 %target, [ptr];\nsetp.ne.u64 %p, %target, 0;\n"
			    "@%p call (out), %target, (arg, 14), proto;\n"
			    "mov.u64 %target, transform;\ncall %target, (arg, 7), proto;\n"
			    "ret;\n}\n" );
			expect_contains( output,
			    "selected[1] = { { reinterpret_cast<const void*>(&transform) } };" );
			expect_contains( output,
			    "static __device__ kd_t64_32 kd_f0(decltype(&transform) kd_target, "
			    "std::uint64_t kd_p0, std::uint32_t kd_p1, std::uint32_t kd_p2)\n{\n"
			    "    kd_b12_4 kd_a0;\n"
			    "    memcpy(kd_a0.b + 0, &kd_p0, 8);\n"
			    "    memcpy(kd_a0.b + 8, &kd_p1, 4);\n"
			    "    const auto kd_bytes = kd_target(kd_a0, kd_p2);\n"
			    "    kd_t64_32 kd_result{};\n"
			    "    memcpy(&kd_result.v0, kd_bytes.b + 0, 8);\n"
			    "    memcpy(&kd_result.v1, kd_bytes.b + 8, 3);\n"
			    "    return kd_result;\n}" );
			expect_contains( output,
			    "    if (kd_r1) { const kd_t64_32 kd_results = "
			    "kd_f0(reinterpret_cast<decltype(&transform)>(kd_r0), kd_r2, kd_r3, "
			    "std::uint32_t{14u}); kd_r4 = kd_results.v0; kd_r5 = kd_results.v1; "
			    "};\n"
			    "    kd_r0 = reinterpret_cast<std::uint64_t>(&transform);\n"
			    "    kd_f0(reinterpret_cast<decltype(&transform)>(kd_r0), kd_r2, "
			    "kd_r3, "
			    "std::uint32_t{7u});\n" );
		}

		TEST( CudaEmitter, KeepsNaturallySizedExternalArraysDistinctFromScalars )
		{
			const auto output = emit_module(
			    ".extern .func (.param .align 4 .b8 r[4]) fetch_bytes(.param .b64 "
			    "addr);\n"
			    ".extern .func (.param .b32 r) hash_bytes(.param .align 4 .b8 a[4]);\n"
			    ".extern .func send_bytes(.param .align 1 .b8 a[1]);\n"
			    ".func caller(.param .b64 ptr) {\n"
			    ".reg .b64 %rd;\n.reg .b32 %r;\n"
			    "ld.param.b64 %rd, [ptr];\n{\n"
			    ".param .b64 arg;\nst.param.b64 [arg], %rd;\n"
			    ".param .align 4 .b8 slot[4];\n"
			    "call.uni (slot), fetch_bytes, (arg);\n"
			    "ld.param.b32 %r, [slot];\n}\n"
			    "st.global.b32 [%rd], %r;\nret;\n}\n" );
			expect_contains( output, " = kd_f0(" );
			EXPECT_EQ(
			    output.rfind( "fetch_bytes(" ), output.find( "fetch_bytes(kd_p0)" ) );
			expect_contains( output,
			    "extern \"C\" __device__ kd_b4_4 fetch_bytes(std::uint64_t);\n"
			    "static __device__ std::uint32_t kd_f0(std::uint64_t kd_p0)\n{\n"
			    "    const auto kd_bytes = fetch_bytes(kd_p0);\n"
			    "    std::uint32_t kd_result{};\n"
			    "    memcpy(&kd_result, kd_bytes.b + 0, 4);\n"
			    "    return kd_result;\n}" );
			expect_contains( output,
			    "    memcpy(kd_a0.b + 0, &kd_p0, 4);\n"
			    "    return hash_bytes(kd_a0);\n}" );
			expect_contains( output,
			    "    kd_b1_1 kd_a0;\n"
			    "    memcpy(kd_a0.b + 0, &kd_p0, 1);\n"
			    "    send_bytes(kd_a0);\n}" );
			EXPECT_EQ( output.find( "#include <cstring>" ),
			    output.rfind( "#include <cstring>" ) );
			EXPECT_EQ( output.find( "struct alignas(4) kd_b4_4" ),
			    output.rfind( "struct alignas(4) kd_b4_4" ) );
		}

		TEST( CudaEmitter, DeclaresExternalVariablesWithTheirSymbol )
		{
			const auto output
			    = emit_module( ".extern .global .align 8 .u32 counter[4];\n"
			                   ".extern .const .f32 scale;\n"
			                   ".extern .global .b8 tail[];\n" );
			expect_contains( output,
			    "extern __device__ alignas(8) std::uint8_t counter[16];\n"
			    "extern __constant__ alignas(4) std::uint8_t scale[4];\n"
			    "extern __device__ alignas(1) std::uint8_t tail[];\n" );
		}

		TEST( CudaEmitter, SpellsAddressInitializersAsPackedPointerMembers )
		{
			const auto output = emit_module(
			    ".global .u32 table[4] = { 1, 2 };\n.const .u32 limit = 5;\n"
			    ".func f() { ret; }\n"
			    ".global .u64 pointers[4] = { generic(table), generic(table)+8, 7, f "
			    "};\n"
			    ".const .u64 limit_address = generic(limit);\n"
			    ".global .u8 packed[10] = { 1, 0xFF(generic(pointers)+8), "
			    "0xFF00(generic(pointers)+8), 0xFF0000(generic(pointers)+8), "
			    "0xFF000000(generic(pointers)+8), 0xFF00000000(generic(pointers)+8), "
			    "0xFF0000000000(generic(pointers)+8), "
			    "0xFF000000000000(generic(pointers)+8), "
			    "0xFF00000000000000(generic(pointers)+8) };\n" );
			expect_contains( output,
			    "__device__ alignas(4) std::uint8_t table[16] = { 1, 0, 0, 0, 2, 0, 0, "
			    "0 };\n"
			    "__constant__ alignas(4) std::uint8_t limit[4] = { 5, 0, 0, 0 };\n" );
			expect_contains( output,
			    "__device__ void kd_f0();\n\n"
			    "#pragma pack(push, 1)\nstruct kd_initializer2\n{\n"
			    "    const void* a0;\n    const void* a8;\n    std::uint8_t b16[8];\n"
			    "    const void* a24;\n};\n#pragma pack(pop)\n"
			    "__device__ alignas(8) kd_initializer2 pointers[1] = { { "
			    "reinterpret_cast<const std::uint8_t*>(table), "
			    "reinterpret_cast<const std::uint8_t*>(table) + 8, "
			    "{ 7, 0, 0, 0, 0, 0, 0, 0 }, reinterpret_cast<const void*>(&kd_f0) } "
			    "};\n"
			    "#pragma pack(push, 1)\nstruct kd_initializer3\n{\n    const void* "
			    "a0;\n};\n"
			    "#pragma pack(pop)\n"
			    "__constant__ alignas(8) kd_initializer3 limit_address[1] = { { "
			    "reinterpret_cast<const std::uint8_t*>(limit) } };\n"
			    "#pragma pack(push, 1)\nstruct kd_initializer4\n{\n"
			    "    std::uint8_t b0[1];\n    const void* a1;\n    std::uint8_t "
			    "b9[1];\n"
			    "};\n#pragma pack(pop)\n"
			    "__device__ alignas(1) kd_initializer4 packed[1] = { { { 1 }, "
			    "reinterpret_cast<const std::uint8_t*>(pointers) + 8, {} } };\n" );
		}

		TEST( CudaEmitter, SpellsGenericAndGlobalPointerParametersAsVoidAtBitUses )
		{
			const auto text
			    = ".version 9.5\n.target sm_80\n.address_size 64\n"
			      ".visible .entry kernel(.param .u64 .ptr .global .align 16 out, "
			      ".param .u64 .ptr ptr, .param .u64 .ptr .local localp, "
			      ".param .u64 raw, .param .u32 .ptr.shared.align 8 q)\n{\n"
			      ".reg .b64 %rd<5>; .reg .b32 %r<2>;\n"
			      "ld.param.u64 %rd1, [out];\nld.param.u64 %rd2, [ptr];\n"
			      "ld.param.u64 %rd3, [localp];\nld.param.u64 %rd4, [raw];\n"
			      "ld.param.u32 %r1, [q];\n"
			      "st.global.u32 [%rd1], %r1;\nst.global.u32 [%rd2], %r1;\n"
			      "st.global.u32 [%rd3], %r1;\nst.global.u32 [%rd4], %r1;\n"
			      "ret;\n}\n";
			const auto parsed = ptx::parse_module( text );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			const auto lifted = ptx::lift( *parsed );
			ASSERT_TRUE( lifted ) << lifted.error().message;
			const auto readable = emit_cuda( *lifted, { .readable = true } );
			ASSERT_TRUE( readable ) << readable.error().message;
			// `.ptr` gives no pointee type or constness; window addresses aren't CUDA pointers.
			expect_contains( *readable,
			    "void* kd_p0, void* kd_p1, std::uint64_t kd_p2, "
			    "std::uint64_t kd_p3, std::uint32_t kd_p4" );
			expect_contains( *readable, "reinterpret_cast<std::uint64_t>(kd_p0)" );
			expect_contains( *readable, "reinterpret_cast<std::uint64_t>(kd_p1)" );
			for ( const std::string_view name : { "kd_p2", "kd_p3", "kd_p4" } )
			{
				EXPECT_EQ( readable->find( "reinterpret_cast<std::uint64_t>("
				               + std::string( name ) + ")" ),
				    std::string::npos )
				    << name;
			}
			const auto flat = emit_cuda( *lifted );
			ASSERT_TRUE( flat ) << flat.error().message;
			expect_contains( *flat,
			    "extern \"C\" __global__ void kernel(std::uint64_t kd_p0, "
			    "std::uint64_t kd_p1, std::uint64_t kd_p2, std::uint64_t kd_p3, "
			    "std::uint32_t kd_p4)" );
			EXPECT_FALSE( flat->contains( "void* kd_p" ) );
			EXPECT_FALSE( flat->contains( "reinterpret_cast<std::uint64_t>(kd_p0)" ) );
		}

		TEST( CudaEmitter, KeepsPointerParameterBitsWhenItsAddressIsTaken )
		{
			const auto text = ".version 9.5\n.target sm_80\n.address_size 64\n"
			                  ".visible .entry target(.param .u64 .ptr .global out, "
			                  ".param .u64 .ptr taken)\n{\n"
			                  ".reg .b64 %rd<3>;\n"
			                  "ld.param.u64 %rd1, [out];\nmov.b64 %rd2, taken;\n"
			                  "st.global.u64 [%rd1], %rd2;\nret;\n}\n"
			                  ".const .u64 selected = target;\n";
			const auto parsed = ptx::parse_module( text );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			const auto lifted = ptx::lift( *parsed );
			ASSERT_TRUE( lifted ) << lifted.error().message;
			const auto output = emit_cuda( *lifted, { .readable = true } );
			ASSERT_TRUE( output ) << output.error().message;
			// `&kd_p1` addresses the parameter slot, not the pointee.
			expect_contains( *output,
			    "extern \"C\" __global__ void target(void* kd_p0, "
			    "__grid_constant__ std::uint64_t const kd_p1)\n{" );
			expect_contains( *output,
			    "static_cast<std::uint64_t>(__cvta_generic_to_grid_constant("
			    "&kd_p1))" );
			expect_contains( *output,
			    "extern \"C\" __global__ void target(void* kd_p0, "
			    "__grid_constant__ std::uint64_t const kd_p1);" );
		}
	}
}
