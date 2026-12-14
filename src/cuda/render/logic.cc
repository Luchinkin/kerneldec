#include "nodes.hh"

#include <string>
#include <string_view>
#include <variant>

namespace kerneldec::cuda::render
{
	namespace
	{
		void shift_amount( context& renderer, ir::expression_id amount )
		{
			if ( const auto* immediate
			    = std::get_if<ir::constant>( &renderer.at( amount ).operation ) )
			{
				renderer.output() += decimal( immediate->value );
				renderer.output() += 'u';
			}
			else
			{
				renderer.operand( amount );
			}
		}

		void logical_shift( context& renderer, ir::expression_id value,
		    ir::expression_id amount, std::string_view symbol, ir::width type )
		{
			const auto bits = ir::bit_count( type );
			const auto* immediate
			    = std::get_if<ir::constant>( &renderer.at( amount ).operation );
			if ( immediate && immediate->value >= bits )
			{
				emit( renderer, ir::constant{ 0 }, type );
				return;
			}
			auto& output = renderer.output();
			if ( small_integer( type ) )
			{
				renderer.begin_cast( type );
			}
			if ( !immediate )
			{
				output += '(';
				renderer.operand( amount );
				output += " < ";
				output += decimal( bits );
				output += "u ? ";
			}
			renderer.arithmetic_operand( value, type );
			output += symbol;
			shift_amount( renderer, amount );
			if ( !immediate )
			{
				output += type == ir::width::b64 ? " : 0ull)" : " : 0u)";
			}
			if ( small_integer( type ) )
			{
				output += ')';
			}
		}

		void write_arithmetic_shift(
		    ir::width type, std::string_view prefix, std::string& output )
		{
			const auto bits = decimal( ir::bit_count( type ) );
			const auto computation = type_name( computation_width( type ) );
			output += "\nstatic __device__ inline ";
			output += type_name( type );
			output += ' ';
			output += prefix;
			output += "sar";
			output += bits;
			output += '(';
			output += computation;
			output += " x, std::uint32_t n)\n{\n    const ";
			output += computation;
			output += " s = ";
			if ( small_integer( type ) )
			{
				output += "static_cast<";
				output += type_name( type );
				output += ">(";
			}
			output += type == ir::width::b64 ? "0ull" : "0u";
			output += " - (x >> ";
			output += decimal( ir::bit_count( type ) - 1 );
			output += small_integer( type ) ? "u));\n" : "u);\n";
			output += "    return static_cast<";
			output += type_name( type );
			output += ">(n < ";
			output += bits;
			output += "u ? ((x ^ s) >> n) ^ s : s);\n}\n";
		}
	}

	void emit( context& renderer, const ir::bitwise_and& operation, ir::width type )
	{
		renderer.integer_binary( operation.left, " & ", operation.right, type );
	}

	void emit( context& renderer, const ir::bitwise_or& operation, ir::width type )
	{
		renderer.integer_binary( operation.left, " | ", operation.right, type );
	}

	void emit( context& renderer, const ir::bitwise_xor& operation, ir::width type )
	{
		renderer.integer_binary( operation.left, " ^ ", operation.right, type );
	}

	void emit( context& renderer, const ir::bitwise_not& operation, ir::width type )
	{
		auto& output = renderer.output();
		if ( small_integer( type ) )
		{
			renderer.begin_cast( type );
		}
		output += type == ir::width::b1 ? '!' : '~';
		renderer.arithmetic_operand( operation.value, type );
		if ( small_integer( type ) )
		{
			output += ')';
		}
	}

	void emit( context& renderer, const ir::shift_left& operation, ir::width type )
	{
		logical_shift( renderer, operation.value, operation.amount, " << ", type );
	}

	void emit( context& renderer, const ir::shift_right_logical& operation, ir::width type )
	{
		logical_shift( renderer, operation.value, operation.amount, " >> ", type );
	}

	void emit( context& renderer, const ir::shift_right_arithmetic& operation, ir::width type )
	{
		auto& output = renderer.output();
		if ( const auto* immediate
		    = std::get_if<ir::constant>( &renderer.at( operation.amount ).operation );
		    immediate && immediate->value >= ir::bit_count( type ) )
		{
			renderer.begin_cast( type );
			emit( renderer, ir::constant{ 0 }, computation_width( type ) );
			output += " - (";
			renderer.arithmetic_operand( operation.value, type );
			output += " >> ";
			output += decimal( ir::bit_count( type ) - 1 );
			output += "u))";
			return;
		}
		renderer.require_helper( write_arithmetic_shift, type );
		output += renderer.prefix();
		output += "sar";
		output += decimal( ir::bit_count( type ) );
		output += '(';
		renderer.argument( operation.value );
		output += ", ";
		if ( renderer.replaced( operation.amount ) )
		{
			renderer.argument( operation.amount );
		}
		else
		{
			shift_amount( renderer, operation.amount );
		}
		output += ')';
	}
}
