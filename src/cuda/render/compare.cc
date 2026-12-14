#include "../structure/control_flow.hh"
#include "nodes.hh"

#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <variant>

namespace kerneldec::cuda::render
{
	namespace
	{
		std::string_view comparison_symbol( ir::comparison relation )
		{
			switch ( relation )
			{
			case ir::comparison::eq:
				return " == ";
			case ir::comparison::ne:
				return " != ";
			case ir::comparison::ult:
			case ir::comparison::slt:
				return " < ";
			case ir::comparison::ule:
			case ir::comparison::sle:
				return " <= ";
			case ir::comparison::ugt:
			case ir::comparison::sgt:
				return " > ";
			case ir::comparison::uge:
			case ir::comparison::sge:
				return " >= ";
			}
			std::unreachable();
		}

		void signed_operand( context& renderer, ir::expression_id id )
		{
			auto& output = renderer.output();
			const auto type = renderer.at( id ).type;
			const auto bits = ir::bit_count( type );
			const auto literal = renderer.literal( id );
			if ( !literal )
			{
				output += "static_cast<std::int";
				output += decimal( bits );
				output += "_t>(";
				renderer.value( id );
				output += ')';
				return;
			}

			const auto sign = std::uint64_t{ 1 } << ( bits - 1 );
			const auto mask = sign | ( sign - 1 );
			const auto value = *literal & mask;
			const bool wide = type == ir::width::b64;
			if ( value == sign )
			{
				// The positive magnitude of the minimum is outside the signed range.
				output += "(-";
				output += decimal( sign - 1 );
				output += wide ? "ll - 1ll)" : " - 1)";
				return;
			}
			if ( value > sign )
			{
				output += '-';
				output += decimal( ( ~value & mask ) + 1 );
			}
			else
			{
				output += decimal( value );
			}
			if ( wide )
			{
				output += "ll";
			}
		}

		void write_single_flush( ir::width, std::string_view prefix, std::string& output )
		{
			output += "\nstatic __device__ inline float ";
			output += prefix;
			output += "flush_f32(std::uint32_t x)\n{\n    return __uint_as_float((x & "
			          "0x7f800000u) == 0u ? x & 0x80000000u : x);\n}\n";
		}

		void write_double_view( ir::width, std::string_view prefix, std::string& output )
		{
			output += "\nstatic __device__ inline double ";
			output += prefix;
			output += "f64_bits(std::uint64_t x)\n{\n    double value;\n    "
			          "memcpy(&value, "
			          "&x, sizeof(value));\n    return value;\n}\n";
		}

		void float_operand( context& renderer, ir::expression_id value, bool flush )
		{
			if ( !flush && renderer.try_float( value ) )
			{
				return;
			}
			auto& output = renderer.output();
			if ( renderer.at( value ).type == ir::width::b64 )
			{
				renderer.require_helper( write_double_view, ir::width::b64 );
				output += renderer.prefix();
				output += "f64_bits(";
			}
			else if ( flush )
			{
				renderer.require_helper( write_single_flush, ir::width::b32 );
				output += renderer.prefix();
				output += "flush_f32(";
			}
			else
			{
				output += "__uint_as_float(";
			}
			renderer.expression( value );
			output += ')';
		}

		void float_relation(
		    context& renderer, const ir::float_compare& operation, std::string_view symbol )
		{
			float_operand( renderer, operation.left, operation.flush_subnormals );
			renderer.output() += symbol;
			float_operand( renderer, operation.right, operation.flush_subnormals );
		}

		void float_self_relation( context& renderer, ir::expression_id value, bool flush,
		    std::string_view symbol )
		{
			float_operand( renderer, value, flush );
			renderer.output() += symbol;
			float_operand( renderer, value, flush );
		}

		// Complement both the relation and its result on unordered inputs.
		ir::float_comparison inverse( ir::float_comparison relation )
		{
			using enum ir::float_comparison;
			switch ( relation )
			{
			case eq:
				return neu;
			case ne:
				return equ;
			case lt:
				return geu;
			case le:
				return gtu;
			case gt:
				return leu;
			case ge:
				return ltu;
			case equ:
				return ne;
			case neu:
				return eq;
			case ltu:
				return ge;
			case leu:
				return gt;
			case gtu:
				return le;
			case geu:
				return lt;
			case num:
				return nan;
			case nan:
				return num;
			}
			std::unreachable();
		}
	}

	void predicate( context& renderer, ir::expression_id id, bool negated, bool nested )
	{
		while ( true )
		{
			if ( const auto replacement = renderer.replaced( id ) )
			{
				id = *replacement;
				continue;
			}
			const auto* invert
			    = std::get_if<ir::bitwise_not>( &renderer.at( id ).operation );
			if ( !invert )
			{
				break;
			}
			negated = !negated;
			id = invert->value;
		}

		auto& output = renderer.output();
		const auto& operation = renderer.at( id ).operation;
		const auto grouped = [ & ]( bool group, auto write )
		{
			if ( group )
			{
				output += '(';
			}
			write();
			if ( group )
			{
				output += ')';
			}
		};
		const auto binary = [ & ]( const auto& pair, std::string_view symbol )
		{
			// Predicate logic is eager, even when the right side folds in a load.
			if ( negated )
			{
				output += '!';
			}
			grouped( nested || negated,
			    [ & ]
			    {
				    predicate( renderer, pair.left, false, true );
				    output += symbol;
				    predicate( renderer, pair.right, false, true );
			    } );
		};
		if ( const auto* both = std::get_if<ir::bitwise_and>( &operation ) )
		{
			binary( *both, " & " );
		}
		else if ( const auto* either = std::get_if<ir::bitwise_or>( &operation ) )
		{
			binary( *either, " | " );
		}
		else if ( const auto* different = std::get_if<ir::bitwise_xor>( &operation ) )
		{
			binary( *different, " ^ " );
		}
		else if ( const auto* integer = std::get_if<ir::compare>( &operation );
		    negated && integer )
		{
			auto comparison = *integer;
			comparison.relation = structure::inverse( comparison.relation );
			grouped( nested, [ & ] { emit( renderer, comparison, ir::width::b1 ); } );
		}
		else if ( const auto* floating = std::get_if<ir::float_compare>( &operation );
		    negated && floating )
		{
			auto comparison = *floating;
			comparison.relation = inverse( comparison.relation );
			grouped( nested, [ & ] { emit( renderer, comparison, ir::width::b1 ); } );
		}
		else
		{
			if ( negated )
			{
				output += '!';
			}
			if ( nested || negated )
			{
				renderer.operand( id );
			}
			else
			{
				renderer.expression( id );
			}
		}
	}

	void emit( context& renderer, const ir::compare& operation, ir::width )
	{
		switch ( operation.relation )
		{
		case ir::comparison::eq:
		case ir::comparison::ne:
		case ir::comparison::ult:
		case ir::comparison::ule:
		case ir::comparison::ugt:
		case ir::comparison::uge:
			renderer.binary( operation.left, comparison_symbol( operation.relation ),
			    operation.right );
			break;
		case ir::comparison::slt:
		case ir::comparison::sle:
		case ir::comparison::sgt:
		case ir::comparison::sge:
			signed_operand( renderer, operation.left );
			renderer.output() += comparison_symbol( operation.relation );
			signed_operand( renderer, operation.right );
			break;
		}
	}

	void emit( context& renderer, const ir::select& operation, ir::width )
	{
		auto& output = renderer.output();
		output += '(';
		if ( renderer.readable() )
		{
			predicate( renderer, operation.condition );
		}
		else
		{
			renderer.operand( operation.condition );
		}
		output += " ? ";
		renderer.operand( operation.when_true );
		output += " : ";
		renderer.operand( operation.when_false );
		output += ')';
	}

	void emit( context& renderer, const ir::float_compare& operation, ir::width )
	{
		auto& output = renderer.output();
		const auto negated = [ & ]( std::string_view symbol )
		{
			output += "!(";
			float_relation( renderer, operation, symbol );
			output += ')';
		};
		const auto unequal = [ & ]
		{
			float_relation( renderer, operation, " < " );
			output += " || ";
			float_relation( renderer, operation, " > " );
		};
		switch ( operation.relation )
		{
		case ir::float_comparison::eq:
			float_relation( renderer, operation, " == " );
			break;
		case ir::float_comparison::ne:
			unequal();
			break;
		case ir::float_comparison::lt:
			float_relation( renderer, operation, " < " );
			break;
		case ir::float_comparison::le:
			float_relation( renderer, operation, " <= " );
			break;
		case ir::float_comparison::gt:
			float_relation( renderer, operation, " > " );
			break;
		case ir::float_comparison::ge:
			float_relation( renderer, operation, " >= " );
			break;
		case ir::float_comparison::equ:
			output += "!(";
			unequal();
			output += ')';
			break;
		case ir::float_comparison::neu:
			float_relation( renderer, operation, " != " );
			break;
		case ir::float_comparison::ltu:
			negated( " >= " );
			break;
		case ir::float_comparison::leu:
			negated( " > " );
			break;
		case ir::float_comparison::gtu:
			negated( " <= " );
			break;
		case ir::float_comparison::geu:
			negated( " < " );
			break;
		case ir::float_comparison::num:
			float_self_relation(
			    renderer, operation.left, operation.flush_subnormals, " == " );
			output += " && ";
			float_self_relation(
			    renderer, operation.right, operation.flush_subnormals, " == " );
			break;
		case ir::float_comparison::nan:
			float_self_relation(
			    renderer, operation.left, operation.flush_subnormals, " != " );
			output += " || ";
			float_self_relation(
			    renderer, operation.right, operation.flush_subnormals, " != " );
			break;
		}
	}

	void emit( context& renderer, const ir::assign_pair& operation )
	{
		auto& output = renderer.output();
		const auto local = [ & ]( std::string_view name, ir::expression_id value )
		{
			output += "const ";
			output += type_name( renderer.at( value ).type );
			output += ' ';
			output += renderer.prefix();
			output += name;
			output += " = ";
			if ( renderer.readable() && renderer.at( value ).type == ir::width::b1 )
			{
				predicate( renderer, value );
			}
			else
			{
				renderer.expression( value );
			}
			output += "; ";
		};
		const auto store = [ & ]( ir::variable_id destination, std::string_view name )
		{
			renderer.name( 'r', destination.index );
			output += " = ";
			output += renderer.prefix();
			output += name;
			output += "; ";
		};
		output += "{ ";
		local( "first", operation.first_value );
		local( "second", operation.second_value );
		store( operation.first, "first" );
		store( operation.second, "second" );
		output += '}';
	}
}
