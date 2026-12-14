#include "nodes.hh"

#include <array>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <initializer_list>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>

namespace kerneldec::cuda::render
{
	namespace
	{
		using ir::float_rounding;

		constexpr std::array<std::string_view, 4> rounding_suffixes{
		    "rn", "rz", "rd", "ru" };
		constexpr std::array<std::string_view, 4> single_binary_names{
		    "__fadd_", "__fsub_", "__fmul_", "__fdiv_" };
		constexpr std::array<std::string_view, 4> double_binary_names{
		    "__dadd_", "__dsub_", "__dmul_", "__ddiv_" };
		constexpr std::array<std::string_view, 9> single_function_names{ "rsqrtf", "__sinf",
		    "__cosf", "__log2f", "exp2f", "__tanhf", "", "__sin2pif", "__cos2pif" };
		constexpr std::array<std::string_view, 7> flushed_function_names{
		    "fp_rsqrt_approx_ftz", "fp_sin_approx_ftz", "fp_cos_approx_ftz",
		    "fp_lg2_approx_ftz", "fp_ex2_approx_ftz", "", "fp_rcp_approx_ftz" };

		bool is_double( ir::width type )
		{
			return type == ir::width::b64;
		}

		std::string intrinsic( std::string_view name, float_rounding rounding )
		{
			std::string result( name );
			result += rounding_suffixes[ std::to_underlying( rounding ) ];
			return result;
		}

		std::string binary_intrinsic(
		    ir::float_binary_operation operation, float_rounding rounding, ir::width type )
		{
			const auto index = std::to_underlying( operation );
			return intrinsic( is_double( type ) ? double_binary_names[ index ]
			                                    : single_binary_names[ index ],
			    rounding );
		}

		std::string unary_intrinsic(
		    ir::float_unary_operation operation, float_rounding rounding, ir::width type )
		{
			const bool reciprocal = operation == ir::float_unary_operation::reciprocal;
			if ( is_double( type ) )
			{
				return intrinsic( reciprocal ? "__drcp_" : "__dsqrt_", rounding );
			}
			return intrinsic( reciprocal ? "__frcp_" : "__fsqrt_", rounding );
		}

		std::string fused_intrinsic( float_rounding rounding, ir::width type )
		{
			return intrinsic( is_double( type ) ? "__fma_" : "__fmaf_", rounding );
		}

		void open_helper( std::string& output, std::string_view result,
		    std::string_view prefix, std::string_view name, std::string_view parameters )
		{
			output += "\nstatic __device__ inline ";
			output += result;
			output += ' ';
			output += prefix;
			output += name;
			output += '(';
			output += parameters;
			output += ")\n{\n";
		}

		void write_views( ir::width type, std::string_view prefix, std::string& output )
		{
			if ( is_double( type ) )
			{
				open_helper(
				    output, "double", prefix, "fp_f64", "std::uint64_t x" );
				output
				    += "    double value;\n    memcpy(&value, &x, sizeof(value));\n"
				       "    return value;\n}\n";
				open_helper(
				    output, "std::uint64_t", prefix, "fp_bits", "double x" );
				output
				    += "    return "
				       "static_cast<std::uint64_t>(__double_as_longlong(x));\n}\n";
				return;
			}
			open_helper( output, "float", prefix, "fp_f32", "std::uint32_t x" );
			output += "    return __uint_as_float(x);\n}\n";
			open_helper( output, "std::uint32_t", prefix, "fp_bits", "float x" );
			output += "    return __float_as_uint(x);\n}\n";
		}

		void write_flush( ir::width, std::string_view prefix, std::string& output )
		{
			open_helper( output, "std::uint32_t", prefix, "fp_ftz", "std::uint32_t x" );
			output += "    return (x & 0x7f800000u) == 0u ? x & 0x80000000u : x;\n}\n";
		}

		void write_saturate( ir::width, std::string_view prefix, std::string& output )
		{
			open_helper( output, "std::uint32_t", prefix, "fp_sat", "std::uint32_t x" );
			output += "    return x > 0x7f800000u ? 0u : (x > 0x3f800000u ? "
			          "0x3f800000u : x);\n"
			          "}\n";
		}

		struct flushed_operation
		{
			std::string name;
			std::size_t arity{};
			std::string result;
			std::string scaled;
		};

		// .ftz flushes subnormal operands and every result whose exponent-unbounded rounding
		// is below 2^-126. An IEEE result of exactly 2^-126 is ambiguous; the operation is
		// then repeated with the result scaled by 2^24, which cannot overflow there.
		void write_flushed( const flushed_operation& operation, std::string_view prefix,
		    std::string& output )
		{
			constexpr std::array<std::string_view, 3> parameters{
			    "std::uint32_t a", "std::uint32_t b", "std::uint32_t c" };
			constexpr std::string_view arguments = "abc";
			constexpr std::string_view values = "xyz";
			std::string list;
			for ( std::size_t index = 0; index < operation.arity; ++index )
			{
				if ( index != 0 )
				{
					list += ", ";
				}
				list += parameters[ index ];
			}
			open_helper( output, "std::uint32_t", prefix, operation.name, list );
			for ( std::size_t index = 0; index < operation.arity; ++index )
			{
				output += "    const float ";
				output += values[ index ];
				output += " = ";
				output += prefix;
				output += "fp_f32(";
				output += prefix;
				output += "fp_ftz(";
				output += arguments[ index ];
				output += "));\n";
			}
			output += "    const std::uint32_t result = ";
			output += prefix;
			output += "fp_bits(";
			output += operation.result;
			output += ");\n    const std::uint32_t magnitude = result & 0x7fffffffu;\n"
			          "    if (magnitude < 0x00800000u";
			if ( !operation.scaled.empty() )
			{
				output += "\n        || (magnitude == 0x00800000u && (";
				output += prefix;
				output += "fp_bits(";
				output += operation.scaled;
				output += ") & 0x7fffffffu) < 0x0c800000u)";
			}
			output += ")\n    {\n        return result & 0x80000000u;\n    }\n"
			          "    return result;\n}\n";
		}

		std::string flushed_name( std::string_view intrinsic_name )
		{
			std::string result( "fp" );
			result += intrinsic_name.substr( 1 );
			result += "_ftz";
			return result;
		}

		template <ir::float_binary_operation Operation, float_rounding Rounding>
		void write_flushed_binary( ir::width, std::string_view prefix, std::string& output )
		{
			const auto name = binary_intrinsic( Operation, Rounding, ir::width::b32 );
			std::string scaled;
			if ( Operation == ir::float_binary_operation::multiply
			    || Operation == ir::float_binary_operation::divide )
			{
				scaled = name + "(__fmul_rn(x, 0x1p24f), y)";
			}
			write_flushed(
			    { flushed_name( name ), 2, name + "(x, y)", scaled }, prefix, output );
		}

		template <float_rounding Rounding>
		void write_flushed_fused( ir::width, std::string_view prefix, std::string& output )
		{
			const auto name = fused_intrinsic( Rounding, ir::width::b32 );
			write_flushed(
			    { flushed_name( name ), 3, name + "(x, y, z)",
			        name + "(__fmul_rn(x, 0x1p24f), y, __fmul_rn(z, 0x1p24f))" },
			    prefix, output );
		}

		template <ir::float_unary_operation Operation, float_rounding Rounding>
		void write_flushed_unary( ir::width, std::string_view prefix, std::string& output )
		{
			const auto name = unary_intrinsic( Operation, Rounding, ir::width::b32 );
			write_flushed( { flushed_name( name ), 1, name + "(x)",
			                   Operation == ir::float_unary_operation::reciprocal
			                       ? name + "(__fmul_rn(x, 0x1p-24f))"
			                       : std::string() },
			    prefix, output );
		}

		template <ir::float_binary_operation Operation>
		constexpr std::array<helper_writer, 4> binary_writers{
		    write_flushed_binary<Operation, float_rounding::nearest_even>,
		    write_flushed_binary<Operation, float_rounding::toward_zero>,
		    write_flushed_binary<Operation, float_rounding::toward_negative>,
		    write_flushed_binary<Operation, float_rounding::toward_positive> };

		template <ir::float_unary_operation Operation>
		constexpr std::array<helper_writer, 4> unary_writers{
		    write_flushed_unary<Operation, float_rounding::nearest_even>,
		    write_flushed_unary<Operation, float_rounding::toward_zero>,
		    write_flushed_unary<Operation, float_rounding::toward_negative>,
		    write_flushed_unary<Operation, float_rounding::toward_positive> };

		constexpr std::array<std::array<helper_writer, 4>, 4> flushed_binary_writers{
		    binary_writers<ir::float_binary_operation::add>,
		    binary_writers<ir::float_binary_operation::subtract>,
		    binary_writers<ir::float_binary_operation::multiply>,
		    binary_writers<ir::float_binary_operation::divide> };
		constexpr std::array<std::array<helper_writer, 4>, 2> flushed_unary_writers{
		    unary_writers<ir::float_unary_operation::reciprocal>,
		    unary_writers<ir::float_unary_operation::square_root> };
		constexpr std::array<helper_writer, 4> flushed_fused_writers{
		    write_flushed_fused<float_rounding::nearest_even>,
		    write_flushed_fused<float_rounding::toward_zero>,
		    write_flushed_fused<float_rounding::toward_negative>,
		    write_flushed_fused<float_rounding::toward_positive> };

		// Exhaustive sm_120 comparisons show each .ftz approximation equals its non-.ftz
		// CUDA intrinsic on flushed operands with a flushed result.
		template <ir::float_function Function>
		void write_flushed_function(
		    ir::width, std::string_view prefix, std::string& output )
		{
			const auto index = std::to_underlying( Function );
			write_flushed(
			    { std::string( flushed_function_names[ index ] ), 1,
			        Function == ir::float_function::reciprocal
			            ? std::string( "__fdividef(1.0f, x)" )
			            : std::string( single_function_names[ index ] ) + "(x)",
			        std::string() },
			    prefix, output );
		}

		constexpr std::array<helper_writer, 7> flushed_function_writers{
		    write_flushed_function<ir::float_function::reciprocal_square_root>,
		    write_flushed_function<ir::float_function::sine>,
		    write_flushed_function<ir::float_function::cosine>,
		    write_flushed_function<ir::float_function::base2_logarithm>,
		    write_flushed_function<ir::float_function::base2_exponential>,
		    write_flushed_function<ir::float_function::hyperbolic_tangent>,
		    write_flushed_function<ir::float_function::reciprocal> };

		// rcp.approx.f32 of a magnitude above 2^126 is subnormal where __fdividef(1.0f, x)
		// returns zero; the hardware result is the scaled reciprocal rounded once more.
		void write_reciprocal( ir::width, std::string_view prefix, std::string& output )
		{
			open_helper( output, "float", prefix, "fp_rcp_approx", "float x" );
			output += "    if (fabsf(x) > 0x1p126f)\n    {\n"
			          "        return __fmul_rn(__fdividef(1.0f, __fmul_rn(x, 0.25f)), "
			          "0.25f);\n    }\n"
			          "    return __fdividef(1.0f, x);\n}\n";
		}

		void write_full_divide( ir::width, std::string_view prefix, std::string& output )
		{
			open_helper( output, "float", prefix, "fp_div_full", "float x, float y" );
			output += "    const float scale = fabsf(y) > 0x1p126f ? 0.25f : 1.0f;\n"
			          "    return __fdividef(__fmul_rn(x, scale), __fmul_rn(y, "
			          "scale));\n}\n";
		}

		void write_flushed_approximate_divide(
		    ir::width, std::string_view prefix, std::string& output )
		{
			write_flushed( { "fp_div_approx_ftz", 2, "__fdividef(x, y)",
			                   "__fdividef(__fmul_rn(x, 0x1p24f), y)" },
			    prefix, output );
		}

		void write_flushed_full_divide(
		    ir::width, std::string_view prefix, std::string& output )
		{
			const auto name = std::string( prefix ) + "fp_div_full";
			write_flushed( { "fp_div_full_ftz", 2, name + "(x, y)",
			                   name + "(__fmul_rn(x, 0x1p24f), y)" },
			    prefix, output );
		}

		std::string extremum_name( const ir::float_extremum& operation )
		{
			std::string name = operation.maximum ? "fp_fmax" : "fp_fmin";
			if ( operation.flush_subnormals )
			{
				name += "_ftz";
			}
			if ( operation.propagate_nan )
			{
				name += "_nan";
			}
			if ( operation.xor_sign_absolute )
			{
				name += "_xorsign_abs";
			}
			return name;
		}

		template <bool Maximum, bool Flush, bool PropagateNan, bool XorSign>
		void write_extremum( ir::width, std::string_view prefix, std::string& output )
		{
			const auto name
			    = extremum_name( { Maximum, PropagateNan, Flush, XorSign, {}, {} } );
			open_helper( output, "std::uint32_t", prefix, name,
			    "std::uint32_t a, std::uint32_t b" );
			for ( const char operand : { 'a', 'b' } )
			{
				output += "    const std::uint32_t ";
				output += static_cast<char>( operand + ( 'x' - 'a' ) );
				output += " = ";
				if ( Flush )
				{
					output += prefix;
					output += "fp_ftz(";
					output += operand;
					output += ')';
				}
				else
				{
					output += operand;
				}
				output += ";\n";
			}
			if ( PropagateNan || XorSign )
			{
				output += "    if ((x & 0x7fffffffu) > 0x7f800000u ";
				output += PropagateNan ? "||" : "&&";
				output += " (y & 0x7fffffffu) > 0x7f800000u)\n"
				          "    {\n        return 0x7fffffffu;\n    }\n";
			}
			const auto operand_value = [ & ]( char value )
			{
				std::string text = std::string( prefix ) + "fp_f32(" + value + ')';
				return XorSign ? "fabsf(" + text + ')' : text;
			};
			output += "    return ";
			output += prefix;
			output += "fp_bits(";
			output += Maximum ? "fmaxf(" : "fminf(";
			output += operand_value( 'x' );
			output += ", ";
			output += operand_value( 'y' );
			output += "))";
			if ( XorSign )
			{
				output += " | ((x ^ y) & 0x80000000u)";
			}
			output += ";\n}\n";
		}

		template <std::size_t Index>
		constexpr helper_writer extremum_writer = write_extremum<( Index & 8u ) != 0,
		    ( Index & 2u ) != 0, ( Index & 1u ) != 0, ( Index & 4u ) != 0>;

		constexpr auto extremum_writers
		    = []<std::size_t... Index>( std::index_sequence<Index...> )
		{ return std::array<helper_writer, 16>{ extremum_writer<Index>... }; }(
		    std::make_index_sequence<16>() );

		std::string sign_name( bool absolute, bool flush, ir::width type )
		{
			std::string name = absolute ? "fp_abs" : "fp_neg";
			name += is_double( type ) ? "64" : "32";
			if ( flush )
			{
				name += "_ftz";
			}
			return name;
		}

		// Single-precision NaN operands yield the canonical NaN; double-precision NaN operands
		// are quieted with their sign unchanged. Only single precision flushes.
		template <bool Absolute, bool Flush>
		void write_sign( ir::width type, std::string_view prefix, std::string& output )
		{
			const bool wide = is_double( type );
			const std::string_view integer = wide ? "std::uint64_t" : "std::uint32_t";
			open_helper( output, integer, prefix, sign_name( Absolute, Flush, type ),
			    std::string( integer ) + " x" );
			output += wide
			    ? "    if ((x & 0x7fffffffffffffffull) > 0x7ff0000000000000ull)\n"
			      "    {\n        return x | 0x0008000000000000ull;\n    }\n"
			    : "    if ((x & 0x7fffffffu) > 0x7f800000u)\n"
			      "    {\n        return 0x7fffffffu;\n    }\n";
			output += "    return (";
			output += Flush ? "(x & 0x7f800000u) == 0u ? x & 0x80000000u : x" : "x";
			if ( Absolute )
			{
				output += wide ? ") & 0x7fffffffffffffffull;\n}\n"
				               : ") & 0x7fffffffu;\n}\n";
			}
			else
			{
				output += wide ? ") ^ 0x8000000000000000ull;\n}\n"
				               : ") ^ 0x80000000u;\n}\n";
			}
		}

		constexpr std::array<helper_writer, 4> sign_writers{ write_sign<false, false>,
		    write_sign<false, true>, write_sign<true, false>, write_sign<true, true> };

		void open_bits( context& renderer, ir::width type )
		{
			renderer.require_helper( write_views, type );
			renderer.output() += renderer.prefix();
			renderer.output() += "fp_bits(";
		}

		void view( context& renderer, ir::expression_id value, ir::width type )
		{
			if ( renderer.try_float( value ) )
			{
				return;
			}
			renderer.require_helper( write_views, type );
			auto& output = renderer.output();
			output += renderer.prefix();
			output += is_double( type ) ? "fp_f64(" : "fp_f32(";
			renderer.argument( value );
			output += ')';
		}

		void float_call( context& renderer, std::string_view name, ir::width type,
		    bool bits, std::initializer_list<ir::expression_id> arguments )
		{
			if ( bits )
			{
				open_bits( renderer, type );
			}
			auto& output = renderer.output();
			output += name;
			output += '(';
			bool first = true;
			for ( const auto argument : arguments )
			{
				if ( !first )
				{
					output += ", ";
				}
				first = false;
				view( renderer, argument, type );
			}
			output += bits ? "))" : ")";
		}

		template <typename Node> bool direct( const Node& operation )
		{
			if constexpr ( std::is_same_v<Node, ir::float_extremum> )
			{
				return !operation.flush_subnormals && !operation.propagate_nan
				    && !operation.xor_sign_absolute;
			}
			else if constexpr ( std::is_same_v<Node, ir::float_approximate> )
			{
				return !operation.flush_subnormals
				    || operation.function == ir::float_function::sine_cycles
				    || operation.function == ir::float_function::cosine_cycles;
			}
			else
			{
				return !operation.flush_subnormals;
			}
		}

		template <typename Node>
		void direct_call(
		    context& renderer, const Node& operation, ir::width type, bool bits )
		{
			if constexpr ( std::is_same_v<Node, ir::float_binary> )
			{
				float_call( renderer,
				    binary_intrinsic(
				        operation.operation, operation.rounding, type ),
				    type, bits, { operation.left, operation.right } );
			}
			else if constexpr ( std::is_same_v<Node, ir::float_fused_multiply_add> )
			{
				float_call( renderer, fused_intrinsic( operation.rounding, type ),
				    type, bits,
				    { operation.left, operation.right, operation.addend } );
			}
			else if constexpr ( std::is_same_v<Node, ir::float_unary> )
			{
				float_call( renderer,
				    unary_intrinsic(
				        operation.operation, operation.rounding, type ),
				    type, bits, { operation.value } );
			}
			else if constexpr ( std::is_same_v<Node, ir::float_extremum> )
			{
				const auto name = is_double( type )
				    ? ( operation.maximum ? "fmax" : "fmin" )
				    : ( operation.maximum ? "fmaxf" : "fminf" );
				float_call( renderer, name, type, bits,
				    { operation.left, operation.right } );
			}
			else if constexpr ( std::is_same_v<Node, ir::float_approximate> )
			{
				if ( operation.function == ir::float_function::reciprocal )
				{
					renderer.require_helper( write_reciprocal, ir::width::b32 );
					float_call( renderer,
					    std::string( renderer.prefix() ) + "fp_rcp_approx",
					    type, bits, { operation.value } );
					return;
				}
				const auto index = std::to_underlying( operation.function );
				float_call( renderer,
				    is_double( type ) ? "rsqrt" : single_function_names[ index ],
				    type, bits, { operation.value } );
			}
			else
			{
				static_assert( std::is_same_v<Node, ir::float_approximate_divide> );
				if ( operation.full_range )
				{
					renderer.require_helper(
					    write_full_divide, ir::width::b32 );
				}
				float_call( renderer,
				    operation.full_range
				        ? std::string( renderer.prefix() ) + "fp_div_full"
				        : std::string( "__fdividef" ),
				    type, bits, { operation.left, operation.right } );
			}
		}

		template <typename Visitor>
		bool visit_direct( const ir::expression& value, Visitor visit )
		{
			return std::visit(
			    [ & ]<typename Node>( const Node& operation )
			    {
				    if constexpr ( std::is_same_v<Node, ir::float_binary>
				        || std::is_same_v<Node, ir::float_fused_multiply_add>
				        || std::is_same_v<Node, ir::float_unary>
				        || std::is_same_v<Node, ir::float_approximate>
				        || std::is_same_v<Node, ir::float_approximate_divide>
				        || std::is_same_v<Node, ir::float_extremum> )
				    {
					    if ( direct( operation ) )
					    {
						    visit( operation );
						    return true;
					    }
				    }
				    return false;
			    },
			    value.operation );
		}

		// Use only short exact decimals so parsing never has to recover rounded
		// bits. Keep exceptional encodings out of host floating-point arithmetic.
		std::optional<double> exact_value( std::uint64_t bits, ir::width type )
		{
			const bool wide = is_double( type );
			const auto exponent = wide ? ( bits >> 52 ) & 0x7ff : ( bits >> 23 ) & 0xff;
			if ( exponent == 0 )
			{
				const auto sign = wide ? 63u : 31u;
				return ( bits & ( ( std::uint64_t{ 1 } << sign ) - 1 ) ) == 0
				    ? std::optional<double>{ 0.0 }
				    : std::nullopt;
			}
			if ( exponent == ( wide ? 0x7ffu : 0xffu ) )
			{
				return std::nullopt;
			}
			const double value = wide ? std::bit_cast<double>( bits )
			                          : static_cast<double>( std::bit_cast<float>(
			                                static_cast<std::uint32_t>( bits ) ) );
			if ( std::abs( value ) > 1000000.0
			    || std::trunc( value * 64 ) != value * 64 )
			{
				return std::nullopt;
			}
			return value;
		}

		bool simple_literal( std::string& output, std::uint64_t bits, ir::width type )
		{
			const auto value = exact_value( bits, type );
			if ( !value )
			{
				return false;
			}
			const bool wide = is_double( type );
			if ( *value == 0.0 )
			{
				output += bits >> ( wide ? 63u : 31u ) ? "-0.0" : "0.0";
				if ( !wide )
				{
					output += 'f';
				}
				return true;
			}
			std::array<char, 24> buffer{};
			auto end = std::to_chars( buffer.data(), buffer.data() + buffer.size(),
			    *value, std::chars_format::fixed, 6 )
			               .ptr;
			while ( end[ -1 ] == '0' && end[ -2 ] != '.' )
			{
				--end;
			}
			output.append( buffer.data(), end );
			if ( !wide )
			{
				output += 'f';
			}
			return true;
		}

		enum class arm_kind : std::uint8_t
		{
			none,
			// A literal whose bits have an exact float spelling.
			literal,
			// A read of float storage: the only arm kind that proves provenance.
			floating,
		};

		arm_kind native_arm( std::span<const ir::expression> expressions,
		    std::span<const local_kind> locals, ir::expression_id id, ir::width type )
		{
			if ( id.index >= expressions.size() )
			{
				return arm_kind::none;
			}
			const auto& value = expressions[ id.index ];
			if ( value.type != type )
			{
				return arm_kind::none;
			}
			if ( const auto* read = std::get_if<ir::variable_read>( &value.operation ) )
			{
				return read->variable.index < locals.size()
				        && locals[ read->variable.index ] == local_kind::floating
				    ? arm_kind::floating
				    : arm_kind::none;
			}
			if ( const auto* constant = std::get_if<ir::constant>( &value.operation ) )
			{
				return exact_value( constant->value, type ) ? arm_kind::literal
				                                            : arm_kind::none;
			}
			return arm_kind::none;
		}

		void helper_call( context& renderer, std::string_view name,
		    std::initializer_list<ir::expression_id> arguments )
		{
			auto& output = renderer.output();
			output += renderer.prefix();
			output += name;
			output += '(';
			bool first = true;
			for ( const auto argument : arguments )
			{
				if ( !first )
				{
					output += ", ";
				}
				first = false;
				renderer.argument( argument );
			}
			output += ')';
		}

		void require_flushed( context& renderer, helper_writer writer )
		{
			renderer.require_helper( write_views, ir::width::b32 );
			renderer.require_helper( write_flush, ir::width::b32 );
			renderer.require_helper( writer, ir::width::b32 );
		}

		void write_pair_views( ir::width, std::string_view prefix, std::string& output )
		{
			open_helper( output, "float2", prefix, "fp_f32x2", "std::uint64_t x" );
			output += "    return "
			          "make_float2(__uint_as_float(static_cast<std::uint32_t>(x)), "
			          "__uint_as_float(static_cast<std::uint32_t>(x >> 32)));\n}\n";
			open_helper( output, "std::uint64_t", prefix, "fp_bits2", "float2 x" );
			output += "    return static_cast<std::uint64_t>(__float_as_uint(x.x)) | "
			          "(static_cast<std::uint64_t>(__float_as_uint(x.y)) << 32);\n}\n";
		}

		constexpr std::array<std::string_view, 3> pair_names{ "fadd2", "fsub2", "fmul2" };

		std::string pair_name(
		    std::string_view operation, float_rounding rounding, bool flush_subnormals )
		{
			std::string name( "fp_" );
			name += operation;
			name += '_';
			name += rounding_suffixes[ std::to_underlying( rounding ) ];
			if ( flush_subnormals )
			{
				name += "_ftz";
			}
			return name;
		}

		// The CUDA sm_100 intrinsics have no subtraction; each lane is __fsub_r*.
		template <float_rounding Rounding>
		void write_pair_subtract( ir::width, std::string_view prefix, std::string& output )
		{
			const auto name = intrinsic( "__fsub_", Rounding );
			open_helper( output, "float2", prefix,
			    pair_name( "fsub2", Rounding, false ), "float2 x, float2 y" );
			output += "    return make_float2(" + name + "(x.x, y.x), " + name
			    + "(x.y, y.y));\n}\n";
		}

		constexpr std::array<helper_writer, 4> pair_subtract_writers{
		    write_pair_subtract<float_rounding::nearest_even>,
		    write_pair_subtract<float_rounding::toward_zero>,
		    write_pair_subtract<float_rounding::toward_negative>,
		    write_pair_subtract<float_rounding::toward_positive> };

		void write_flushed_pair( std::string_view name, std::string_view scalar,
		    std::size_t arity, std::string_view prefix, std::string& output )
		{
			constexpr std::array<std::string_view, 3> parameters{
			    "std::uint64_t a", "std::uint64_t b", "std::uint64_t c" };
			constexpr std::string_view arguments = "abc";
			std::string list;
			for ( std::size_t index = 0; index < arity; ++index )
			{
				list += index == 0 ? "" : ", ";
				list += parameters[ index ];
			}
			open_helper( output, "std::uint64_t", prefix, name, list );
			for ( const std::string_view half : { "low", "high" } )
			{
				output += "    const std::uint64_t ";
				output += half;
				output += " = ";
				output += prefix;
				output += scalar;
				output += '(';
				for ( std::size_t index = 0; index < arity; ++index )
				{
					output += index == 0 ? "static_cast<std::uint32_t>("
					                     : ", static_cast<std::uint32_t>(";
					output += arguments[ index ];
					output += half == "high" ? " >> 32)" : ")";
				}
				output += ");\n";
			}
			output += "    return low | (high << 32);\n}\n";
		}

		template <ir::float_binary_operation Operation, float_rounding Rounding>
		void write_flushed_pair_binary(
		    ir::width, std::string_view prefix, std::string& output )
		{
			write_flushed_pair(
			    pair_name(
			        pair_names[ std::to_underlying( Operation ) ], Rounding, true ),
			    flushed_name( binary_intrinsic( Operation, Rounding, ir::width::b32 ) ),
			    2, prefix, output );
		}

		template <float_rounding Rounding>
		void write_flushed_pair_fused(
		    ir::width, std::string_view prefix, std::string& output )
		{
			write_flushed_pair( pair_name( "ffma2", Rounding, true ),
			    flushed_name( fused_intrinsic( Rounding, ir::width::b32 ) ), 3, prefix,
			    output );
		}

		template <ir::float_binary_operation Operation>
		constexpr std::array<helper_writer, 4> pair_binary_writers{
		    write_flushed_pair_binary<Operation, float_rounding::nearest_even>,
		    write_flushed_pair_binary<Operation, float_rounding::toward_zero>,
		    write_flushed_pair_binary<Operation, float_rounding::toward_negative>,
		    write_flushed_pair_binary<Operation, float_rounding::toward_positive> };

		constexpr std::array<std::array<helper_writer, 4>, 3> flushed_pair_binary_writers{
		    pair_binary_writers<ir::float_binary_operation::add>,
		    pair_binary_writers<ir::float_binary_operation::subtract>,
		    pair_binary_writers<ir::float_binary_operation::multiply> };
		constexpr std::array<helper_writer, 4> flushed_pair_fused_writers{
		    write_flushed_pair_fused<float_rounding::nearest_even>,
		    write_flushed_pair_fused<float_rounding::toward_zero>,
		    write_flushed_pair_fused<float_rounding::toward_negative>,
		    write_flushed_pair_fused<float_rounding::toward_positive> };

		void pair_call( context& renderer, std::string_view name,
		    std::initializer_list<ir::expression_id> arguments )
		{
			renderer.require_helper( write_pair_views, ir::width::b64 );
			auto& output = renderer.output();
			output += renderer.prefix();
			output += "fp_bits2(";
			output += name;
			output += '(';
			bool first = true;
			for ( const auto argument : arguments )
			{
				output += first ? "" : ", ";
				first = false;
				output += renderer.prefix();
				output += "fp_f32x2(";
				renderer.argument( argument );
				output += ')';
			}
			output += "))";
		}
	}

	bool native_scalar( const ir::expression& value,
	    std::span<const ir::expression> expressions, std::span<const local_kind> locals )
	{
		if ( value.type != ir::width::b32 && value.type != ir::width::b64 )
		{
			return false;
		}
		if ( const auto* load = std::get_if<ir::load>( &value.operation ) )
		{
			return native_load( *load, value.type );
		}
		if ( const auto* selection = std::get_if<ir::select>( &value.operation ) )
		{
			const auto when_true
			    = native_arm( expressions, locals, selection->when_true, value.type );
			const auto when_false
			    = native_arm( expressions, locals, selection->when_false, value.type );
			// Two exact literal encodings could be any integer value, so float
			// storage needs an arm that reads float storage.
			return when_true != arm_kind::none && when_false != arm_kind::none
			    && ( when_true == arm_kind::floating
			        || when_false == arm_kind::floating );
		}
		return visit_direct( value, []( const auto& ) { } );
	}

	bool context::floating( std::uint32_t variable ) const
	{
		return variable < readable_.locals.size()
		    && readable_.locals[ variable ] == local_kind::floating;
	}

	void context::register_read( std::uint32_t variable, bool bits )
	{
		const bool convert = bits && floating( variable );
		if ( convert )
		{
			open_bits( *this, kernel_.variables[ variable ] );
		}
		// A redirected write never renames the operands of its own statement.
		const auto saved = std::exchange( statement_, std::nullopt );
		name( 'r', variable );
		statement_ = saved;
		if ( convert )
		{
			*output_ += ')';
		}
	}

	void context::assigned_value( const ir::assign& operation )
	{
		if ( floating( operation.destination.index ) )
		{
			view( *this, operation.value, at( operation.value ).type );
		}
		else
		{
			value( operation.value );
		}
	}

	bool context::try_float( ir::expression_id id )
	{
		if ( !readable() )
		{
			return false;
		}
		const auto type = at( id ).type;
		if ( type != ir::width::b32 && type != ir::width::b64 )
		{
			return false;
		}
		while ( const auto source = replaced( id ) )
		{
			id = *source;
		}
		const auto& expression = at( id );
		if ( const auto* read = std::get_if<ir::variable_read>( &expression.operation ) )
		{
			if ( !floating( read->variable.index ) )
			{
				return false;
			}
			register_read( read->variable.index, false );
			return true;
		}
		if ( const auto* read = std::get_if<ir::parameter_read>( &expression.operation ) )
		{
			if ( !floating_parameter( read->parameter.index ) )
			{
				return false;
			}
			parameter_name( read->parameter.index );
			return true;
		}
		if ( const auto* constant = std::get_if<ir::constant>( &expression.operation ) )
		{
			return simple_literal( *output_, constant->value, type );
		}
		if ( const auto* selection = std::get_if<ir::select>( &expression.operation ) )
		{
			return try_float_select( *selection, type );
		}
		if ( const auto* load = std::get_if<ir::load>( &expression.operation ) )
		{
			if ( !native_load( *load, type ) )
			{
				return false;
			}
			float_load( *this, *load, type );
			return true;
		}
		return visit_direct( expression, [ & ]( const auto& operation )
		           { direct_call( *this, operation, type, false ); } )
		    || try_float_conversion( id );
	}

	// Check both arms before emitting anything. Unlike storage classification,
	// a float consumer can interpret two exact literals as floats.
	bool context::try_float_select( const ir::select& operation, ir::width type )
	{
		const auto arm = [ & ]( ir::expression_id id )
		{
			while ( const auto source = replaced( id ) )
			{
				id = *source;
			}
			return native_arm( kernel_.expressions, readable_.locals, id, type )
			    != arm_kind::none;
		};
		if ( !arm( operation.when_true ) || !arm( operation.when_false ) )
		{
			return false;
		}
		*output_ += '(';
		predicate( *this, operation.condition );
		*output_ += " ? ";
		view( *this, operation.when_true, type );
		*output_ += " : ";
		view( *this, operation.when_false, type );
		*output_ += ')';
		return true;
	}

	void emit( context& renderer, const ir::float_binary& operation, ir::width type )
	{
		if ( direct( operation ) )
		{
			direct_call( renderer, operation, type, true );
			return;
		}
		const auto name = binary_intrinsic( operation.operation, operation.rounding, type );
		require_flushed( renderer,
		    flushed_binary_writers[ std::to_underlying( operation.operation ) ]
		                          [ std::to_underlying( operation.rounding ) ] );
		helper_call( renderer, flushed_name( name ), { operation.left, operation.right } );
	}

	void emit(
	    context& renderer, const ir::float_fused_multiply_add& operation, ir::width type )
	{
		if ( direct( operation ) )
		{
			direct_call( renderer, operation, type, true );
			return;
		}
		const auto name = fused_intrinsic( operation.rounding, type );
		require_flushed(
		    renderer, flushed_fused_writers[ std::to_underlying( operation.rounding ) ] );
		helper_call( renderer, flushed_name( name ),
		    { operation.left, operation.right, operation.addend } );
	}

	void emit( context& renderer, const ir::float_unary& operation, ir::width type )
	{
		if ( direct( operation ) )
		{
			direct_call( renderer, operation, type, true );
			return;
		}
		const auto name = unary_intrinsic( operation.operation, operation.rounding, type );
		require_flushed( renderer,
		    flushed_unary_writers[ std::to_underlying( operation.operation ) ]
		                         [ std::to_underlying( operation.rounding ) ] );
		helper_call( renderer, flushed_name( name ), { operation.value } );
	}

	void emit( context& renderer, const ir::float_approximate& operation, ir::width type )
	{
		if ( direct( operation ) )
		{
			direct_call( renderer, operation, type, true );
			return;
		}
		const auto index = std::to_underlying( operation.function );
		require_flushed( renderer, flushed_function_writers[ index ] );
		helper_call( renderer, flushed_function_names[ index ], { operation.value } );
	}

	void emit(
	    context& renderer, const ir::float_approximate_divide& operation, ir::width type )
	{
		if ( direct( operation ) )
		{
			direct_call( renderer, operation, type, true );
			return;
		}
		if ( operation.full_range )
		{
			renderer.require_helper( write_full_divide, ir::width::b32 );
		}
		require_flushed( renderer,
		    operation.full_range ? write_flushed_full_divide
		                         : write_flushed_approximate_divide );
		helper_call( renderer,
		    operation.full_range ? "fp_div_full_ftz" : "fp_div_approx_ftz",
		    { operation.left, operation.right } );
	}

	void emit( context& renderer, const ir::float_saturate& operation, ir::width )
	{
		renderer.require_helper( write_saturate, ir::width::b32 );
		helper_call( renderer, "fp_sat", { operation.value } );
	}

	void emit( context& renderer, const ir::float_extremum& operation, ir::width type )
	{
		if ( direct( operation ) )
		{
			direct_call( renderer, operation, type, true );
			return;
		}
		renderer.require_helper( write_views, ir::width::b32 );
		if ( operation.flush_subnormals )
		{
			renderer.require_helper( write_flush, ir::width::b32 );
		}
		renderer.require_helper( extremum_writers[ ( operation.maximum ? 8u : 0u )
		                             + ( operation.xor_sign_absolute ? 4u : 0u )
		                             + ( operation.flush_subnormals ? 2u : 0u )
		                             + ( operation.propagate_nan ? 1u : 0u ) ],
		    ir::width::b32 );
		helper_call(
		    renderer, extremum_name( operation ), { operation.left, operation.right } );
	}

	void emit( context& renderer, const ir::float_negate& operation, ir::width type )
	{
		renderer.require_helper(
		    sign_writers[ operation.flush_subnormals ? 1u : 0u ], type );
		helper_call( renderer, sign_name( false, operation.flush_subnormals, type ),
		    { operation.value } );
	}

	void emit( context& renderer, const ir::float_absolute& operation, ir::width type )
	{
		renderer.require_helper(
		    sign_writers[ operation.flush_subnormals ? 3u : 2u ], type );
		helper_call( renderer, sign_name( true, operation.flush_subnormals, type ),
		    { operation.value } );
	}

	// The sm_100 __fadd2_r*, __fmul2_r* and __ffma2_r* intrinsics compile to add/mul/fma
	// .r*.f32x2 (NVCC 13.5).
	void emit( context& renderer, const ir::float_pair_binary& operation, ir::width )
	{
		const auto index = std::to_underlying( operation.operation );
		const auto rounding = std::to_underlying( operation.rounding );
		if ( operation.flush_subnormals )
		{
			require_flushed( renderer, flushed_binary_writers[ index ][ rounding ] );
			renderer.require_helper(
			    flushed_pair_binary_writers[ index ][ rounding ], ir::width::b64 );
			helper_call( renderer,
			    pair_name( pair_names[ index ], operation.rounding, true ),
			    { operation.left, operation.right } );
			return;
		}
		if ( operation.operation == ir::float_binary_operation::subtract )
		{
			renderer.require_helper(
			    pair_subtract_writers[ rounding ], ir::width::b64 );
			pair_call( renderer,
			    std::string( renderer.prefix() )
			        + pair_name( "fsub2", operation.rounding, false ),
			    { operation.left, operation.right } );
			return;
		}
		pair_call( renderer,
		    intrinsic( operation.operation == ir::float_binary_operation::add ? "__fadd2_"
		                                                                      : "__fmul2_",
		        operation.rounding ),
		    { operation.left, operation.right } );
	}

	void emit(
	    context& renderer, const ir::float_pair_fused_multiply_add& operation, ir::width )
	{
		const auto rounding = std::to_underlying( operation.rounding );
		if ( operation.flush_subnormals )
		{
			require_flushed( renderer, flushed_fused_writers[ rounding ] );
			renderer.require_helper(
			    flushed_pair_fused_writers[ rounding ], ir::width::b64 );
			helper_call( renderer, pair_name( "ffma2", operation.rounding, true ),
			    { operation.left, operation.right, operation.addend } );
			return;
		}
		pair_call( renderer, intrinsic( "__ffma2_", operation.rounding ),
		    { operation.left, operation.right, operation.addend } );
	}
}
