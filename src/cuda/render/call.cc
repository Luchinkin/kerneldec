#include "nodes.hh"

#include <algorithm>
#include <span>
#include <string_view>
#include <vector>

namespace kerneldec::cuda::render
{
	namespace
	{
		std::string_view space_conversion( ir::address_space space )
		{
			switch ( space )
			{
			case ir::address_space::shared:
				return "__cvta_generic_to_shared(";
			case ir::address_space::local:
				return "__cvta_generic_to_local(";
			case ir::address_space::constant:
				return "__cvta_generic_to_constant(";
			case ir::address_space::global:
			case ir::address_space::generic:
			case ir::address_space::param:
				break;
			}
			return "__cvta_generic_to_global(";
		}

		void arguments( context& renderer, std::span<const ir::expression_id> values,
		    const ir::indirect_call* adapted )
		{
			auto& output = renderer.output();
			output += '(';
			if ( adapted )
			{
				output += "reinterpret_cast<decltype(&";
				renderer.function_symbol( *adapted->abi_function );
				output += ")>(";
				renderer.argument( adapted->target );
				output += ')';
			}
			bool first = !adapted;
			for ( const auto argument : values )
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

		template <typename Callee>
		void call_with_results( context& renderer, std::span<const ir::variable_id> results,
		    std::span<const ir::expression_id> values, Callee callee,
		    const ir::indirect_call* adapted = nullptr )
		{
			auto& output = renderer.output();
			if ( results.size() == 1 )
			{
				renderer.name( 'r', results.front().index );
				output += " = ";
			}
			else if ( results.size() > 1 )
			{
				std::vector<ir::width> types;
				types.reserve( results.size() );
				for ( const auto result : results )
				{
					types.push_back(
					    renderer.kernel().variables[ result.index ] );
				}
				output += "{ const ";
				result_type( output, renderer.prefix(), types );
				output += ' ';
				output += renderer.prefix();
				output += "results = ";
			}
			callee();
			arguments( renderer, values, adapted );
			if ( results.size() > 1 )
			{
				for ( std::size_t index = 0; index < results.size(); ++index )
				{
					output += "; ";
					renderer.name( 'r', results[ index ].index );
					output += " = ";
					output += renderer.prefix();
					output += "results.v";
					output += decimal( index );
				}
				output += "; }";
			}
		}

		void declare_slot( std::string& output, const ir::call_slot& slot,
		    std::string_view name, std::size_t index = 0 )
		{
			if ( slot.array )
			{
				output += ".param .align ";
				output += decimal( slot.alignment );
				output += " .b8 ";
			}
			else
			{
				output += slot.size_bytes == 8 ? ".param .b64 " : ".param .b32 ";
			}
			output += name;
			if ( name == "argument" )
			{
				output += decimal( index );
			}
			if ( slot.array )
			{
				output += '[';
				output += decimal( slot.size_bytes );
				output += ']';
			}
		}

		bool whole_operand( const ir::call_slot& slot )
		{
			return slot.transfers.size() == 1 && slot.transfers.front().count == 1
			    && ( slot.size_bytes == 4 || slot.size_bytes == 8 );
		}

		std::size_t operand_count( const ir::call_transfer& transfer )
		{
			return transfer.bits == ir::width::b128 ? 2 : transfer.count;
		}

		// Aligned lanes fit in one ABI chunk. A b128 store consumes two entire chunks.
		template <typename Lane> void for_lanes( const ir::call_slot& slot, Lane lane )
		{
			for ( const auto& transfer : slot.transfers )
			{
				const auto bits = transfer.bits == ir::width::b128 ? ir::width::b64
				                                                   : transfer.bits;
				for ( std::size_t index = 0; index < operand_count( transfer );
				    ++index )
				{
					lane( bits,
					    transfer.offset
					        + index * ( ir::bit_count( bits ) / 8 ) );
				}
			}
		}

		char lane_constraint( ir::width bits )
		{
			return bits == ir::width::b64 ? 'l' : bits == ir::width::b32 ? 'r' : 'h';
		}

		void lane_list( std::string& output, std::size_t first, std::size_t count )
		{
			if ( count > 1 )
			{
				output += '{';
			}
			for ( std::size_t index = 0; index < count; ++index )
			{
				if ( index != 0 )
				{
					output += ", ";
				}
				output += '%';
				output += decimal( first + index );
			}
			if ( count > 1 )
			{
				output += '}';
			}
		}

		void end_address( std::string& output, std::uint32_t offset )
		{
			if ( offset != 0 )
			{
				output += '+';
				output += decimal( offset );
			}
			output += ']';
		}

		void staged_stores(
		    std::string& output, std::span<const ir::call_slot> inputs, std::size_t first )
		{
			// Finish all packing before the contiguous st.param/call/ld.param group.
			auto operand = first;
			for ( const auto& slot : inputs )
			{
				for ( const auto& transfer : slot.transfers )
				{
					if ( transfer.bits == ir::width::b128 )
					{
						output += ".reg .b128 wide";
						output += decimal( operand );
						output += "; mov.b128 wide";
						output += decimal( operand );
						output += ", ";
						lane_list( output, operand, 2 );
						output += "; ";
					}
					operand += operand_count( transfer );
				}
			}
			operand = first;
			for ( std::size_t index = 0; index < inputs.size(); ++index )
			{
				for ( const auto& transfer : inputs[ index ].transfers )
				{
					output += "st";
					parameter_suffix( output, transfer );
					output += " [argument";
					output += decimal( index );
					end_address( output, transfer.offset );
					output += ", ";
					if ( transfer.bits == ir::width::b128 )
					{
						output += "wide";
						output += decimal( operand );
					}
					else
					{
						lane_list( output, operand, transfer.count );
					}
					output += "; ";
					operand += operand_count( transfer );
				}
			}
		}

		void staged_inputs( context& renderer, std::span<const ir::call_slot> inputs,
		    std::span<const ir::expression_id> arguments, bool bound )
		{
			auto& output = renderer.output();
			std::size_t base = 0;
			for ( const auto& slot : inputs )
			{
				for_lanes( slot,
				    [ & ]( ir::width bits, std::size_t offset )
				    {
					    output += ", \"";
					    output += lane_constraint( bits );
					    output += "\"(";
					    if ( bound )
					    {
						    renderer.begin_cast( bits == ir::width::b8
						            ? ir::width::b16
						            : bits );
						    output += renderer.prefix();
						    output += "chunk";
						    output += decimal( base + offset / 8 );
						    if ( offset % 8 != 0 )
						    {
							    output += " >> ";
							    output += decimal( offset % 8 * 8 );
						    }
						    output += ')';
					    }
					    else
					    {
						    renderer.expression( arguments[ base ] );
					    }
					    output += ')';
				    } );
				base += ( slot.size_bytes + 7 ) / 8;
			}
		}

		void assemble_result( context& renderer, const ir::call_slot& slot,
		    std::span<const ir::variable_id> results )
		{
			auto& output = renderer.output();
			for_lanes( slot,
			    [ & ]( ir::width bits, std::size_t offset )
			    {
				    const auto shift = offset % 8 * 8;
				    if ( shift == 0 )
				    {
					    output += "; ";
					    renderer.name( 'r', results[ offset / 8 ].index );
					    output += " = ";
				    }
				    else
				    {
					    output += " | ";
					    renderer.begin_cast( ir::width::b64 );
				    }
				    // A signed byte load can fill the upper bits of its h operand.
				    if ( bits == ir::width::b8 )
				    {
					    renderer.begin_cast( ir::width::b8 );
				    }
				    output += renderer.prefix();
				    output += "lane";
				    output += decimal( offset );
				    if ( bits == ir::width::b8 )
				    {
					    output += ')';
				    }
				    if ( shift != 0 )
				    {
					    output += ") << ";
					    output += decimal( shift );
				    }
			    } );
		}

		// Keep the parameter transfers and their consuming call in one PTX scope.
		// Even a known callee uses its address so the prototype and call obey the ABI.
		template <typename Call, typename Target>
		void staged_call( context& renderer, const Call& operation, Target target )
		{
			const auto& staging = *operation.staging;
			const auto& inputs = staging.arguments;
			const bool capture = !operation.results.empty();
			const bool split = capture && !whole_operand( *staging.result );
			const bool bound = !std::ranges::all_of( inputs, whole_operand );
			auto& output = renderer.output();
			if ( bound || split )
			{
				output += "{ ";
			}
			if ( bound )
			{
				for ( std::size_t index = 0; index < operation.arguments.size();
				    ++index )
				{
					const auto value = operation.arguments[ index ];
					output += "const ";
					output += type_name( renderer.at( value ).type );
					output += ' ';
					output += renderer.prefix();
					output += "chunk";
					output += decimal( index );
					output += " = ";
					renderer.value( value );
					output += "; ";
				}
			}
			std::size_t outputs = capture ? 1 : 0;
			if ( split )
			{
				outputs = 0;
				for_lanes( *staging.result,
				    [ & ]( ir::width bits, std::size_t offset )
				    {
					    output += type_name(
					        bits == ir::width::b8 ? ir::width::b16 : bits );
					    output += ' ';
					    output += renderer.prefix();
					    output += "lane";
					    output += decimal( offset );
					    output += "; ";
					    ++outputs;
				    } );
			}
			output += "asm volatile(\"{ ";
			for ( std::size_t index = 0; index < inputs.size(); ++index )
			{
				declare_slot( output, inputs[ index ], "argument", index );
				output += "; ";
			}
			if ( staging.result )
			{
				declare_slot( output, *staging.result, "result" );
				output += "; ";
			}
			output += "proto: .callprototype ";
			if ( staging.result )
			{
				output += '(';
				declare_slot( output, *staging.result, "_" );
				output += ") ";
			}
			output += '_';
			if ( !inputs.empty() )
			{
				output += " (";
				for ( std::size_t index = 0; index < inputs.size(); ++index )
				{
					if ( index != 0 )
					{
						output += ", ";
					}
					declare_slot( output, inputs[ index ], "_" );
				}
				output += ')';
			}
			output += "; ";
			staged_stores( output, inputs, outputs + 1 );
			output += staging.uniform ? "call.uni " : "call ";
			if ( staging.result )
			{
				output += "(result), ";
			}
			output += '%';
			output += decimal( outputs );
			output += ", (";
			for ( std::size_t index = 0; index < inputs.size(); ++index )
			{
				if ( index != 0 )
				{
					output += ", ";
				}
				output += "argument";
				output += decimal( index );
			}
			output += "), proto; ";
			if ( capture )
			{
				std::size_t operand = 0;
				for ( const auto& transfer : staging.result->transfers )
				{
					output += "ld";
					parameter_suffix( output, transfer );
					output += ' ';
					lane_list( output, operand, transfer.count );
					output += ", [result";
					end_address( output, transfer.offset );
					output += "; ";
					operand += transfer.count;
				}
			}
			output += "}\" : ";
			if ( capture )
			{
				for_lanes( *staging.result,
				    [ & ]( ir::width bits, std::size_t offset )
				    {
					    output += offset == 0 ? "\"=" : ", \"=";
					    output += lane_constraint( bits );
					    output += "\"(";
					    if ( split )
					    {
						    output += renderer.prefix();
						    output += "lane";
						    output += decimal( offset );
					    }
					    else
					    {
						    renderer.name(
						        'r', operation.results.front().index );
					    }
					    output += ')';
				    } );
			}
			output += " : \"l\"(";
			target();
			output += ')';
			staged_inputs( renderer, inputs, operation.arguments, bound );
			output += " : \"memory\")";
			if ( split )
			{
				assemble_result( renderer, *staging.result, operation.results );
			}
			if ( bound || split )
			{
				output += "; }";
			}
		}

		void write_parameter_load(
		    ir::width type, std::string_view prefix, std::string& output )
		{
			const auto name = type_name( type );
			output += "\nstatic __device__ inline ";
			output += name;
			output += ' ';
			output += prefix;
			output += "param";
			output += decimal( ir::bit_count( type ) );
			output += "(const void* parameter, std::uint32_t offset)\n{\n    ";
			output += name;
			output += " value;\n    memcpy(&value, static_cast<const unsigned "
			          "char*>(parameter) "
			          "+ offset, sizeof(value));\n    return value;\n}\n";
		}
	}

	void write_cstring_include( ir::width, std::string_view, std::string& output )
	{
		output += "\n#include <cstring>\n";
	}

	void result_type(
	    std::string& output, std::string_view prefix, std::span<const ir::width> types )
	{
		if ( types.empty() )
		{
			output += "void";
			return;
		}
		if ( types.size() == 1 )
		{
			output += type_name( types.front() );
			return;
		}
		output += prefix;
		output += 't';
		bool first = true;
		for ( const auto type : types )
		{
			if ( !first )
			{
				output += '_';
			}
			first = false;
			output += decimal( ir::bit_count( type ) );
		}
	}

	void result_struct(
	    std::string& output, std::string_view prefix, std::span<const ir::width> types )
	{
		output += "struct ";
		result_type( output, prefix, types );
		output += "\n{\n";
		for ( std::size_t index = 0; index < types.size(); ++index )
		{
			output += "    ";
			output += type_name( types[ index ] );
			output += " v";
			output += decimal( index );
			output += ";\n";
		}
		output += "};\n";
	}

	// PTX `mov` of a variable yields its address in its own state space.
	void emit( context& renderer, const ir::symbol_address& operation, ir::width )
	{
		auto& output = renderer.output();
		const auto& variable = renderer.memory_variable( operation.variable );
		if ( variable.unified )
		{
			// The getter already returns a .global address, not a generic pointer.
			renderer.variable_name( operation.variable );
			output += "()";
			return;
		}
		output += "static_cast<std::uint64_t>(";
		output += space_conversion( variable.space );
		renderer.variable_name( operation.variable );
		output += "))";
	}

	// PTX `mov` takes the actual code address, even when calls need an ABI adapter.
	void emit( context& renderer, const ir::function_address& operation, ir::width )
	{
		auto& output = renderer.output();
		output += "reinterpret_cast<std::uint64_t>(&";
		if ( operation.kernel )
		{
			renderer.name( 'k', operation.function );
		}
		else
		{
			renderer.function_symbol( operation.function );
		}
		output += ')';
	}

	void emit( context& renderer, const ir::parameter_load& operation, ir::width type )
	{
		const auto& kernel = renderer.kernel();
		const auto index = operation.parameter.index;
		if ( renderer.readable() && index < kernel.parameters.size() )
		{
			const auto& parameter = kernel.parameters[ index ];
			// Only a by-value aggregate parameter is declared as the layout struct;
			// scalars and device-function chunks keep their own types.
			if ( const auto* layouts = renderer.parameter_layouts();
			    layouts && parameter.aggregate() )
			{
				const auto layout = layouts->find(
				    { parameter.size_bytes, parameter.alignment } );
				if ( layout != layouts->end() )
				{
					const auto field = std::ranges::find_if( layout->second,
					    [ & ]( const structure::parameter_field& candidate )
					    {
						    return candidate.offset == operation.offset
						        && candidate.type == type;
					    } );
					if ( field != layout->second.end() )
					{
						auto& output = renderer.output();
						renderer.parameter_name( index );
						output += ".field_";
						output += decimal( operation.offset );
						return;
					}
				}
			}
		}
		renderer.require_helper( write_cstring_include, ir::width::b8 );
		renderer.require_helper( write_parameter_load, type );
		auto& output = renderer.output();
		output += renderer.prefix();
		output += "param";
		output += decimal( ir::bit_count( type ) );
		output += "(&";
		renderer.parameter_name( operation.parameter.index );
		output += ", ";
		output += decimal( operation.offset );
		output += "u)";
	}

	void emit( context& renderer, const ir::parameter_address& operation, ir::width )
	{
		auto& output = renderer.output();
		const auto index = operation.parameter.index;
		const bool grid = renderer.kernel().parameters[ index ].grid_constant;
		output += grid ? "static_cast<std::uint64_t>(__cvta_generic_to_grid_constant(&"
		               : "reinterpret_cast<std::uint64_t>(&";
		renderer.parameter_name( index );
		output += grid ? "))" : ")";
	}

	void emit( context& renderer, const ir::call& operation )
	{
		if ( operation.staging )
		{
			staged_call( renderer, operation,
			    [ & ]
			    {
				    renderer.output() += "reinterpret_cast<std::uint64_t>(&";
				    renderer.function_symbol( operation.function );
				    renderer.output() += ')';
			    } );
			return;
		}
		call_with_results( renderer, operation.results, operation.arguments,
		    [ & ] { renderer.name( 'f', operation.function ); } );
	}

	void emit( context& renderer, const ir::indirect_call& operation )
	{
		if ( operation.staging )
		{
			staged_call( renderer, operation,
			    [ & ] { renderer.expression( operation.target ); } );
			return;
		}
		if ( operation.abi_function )
		{
			call_with_results(
			    renderer, operation.results, operation.arguments,
			    [ & ] { renderer.name( 'f', *operation.abi_function ); }, &operation );
			return;
		}
		call_with_results( renderer, operation.results, operation.arguments,
		    [ & ]
		    {
			    auto& output = renderer.output();
			    output += "reinterpret_cast<";
			    result_type( output, renderer.prefix(), operation.result_types );
			    output += " (*)(";
			    bool first = true;
			    for ( const auto type : operation.parameters )
			    {
				    if ( !first )
				    {
					    output += ", ";
				    }
				    first = false;
				    output += type_name( type );
			    }
			    output += ")>(";
			    renderer.argument( operation.target );
			    output += ')';
		    } );
	}

	// PTX leaves an index outside the target list undefined; it falls through here.
	void emit( context& renderer, const ir::indexed_branch& operation )
	{
		auto& output = renderer.output();
		output += "switch (";
		renderer.expression( operation.index );
		output += ") {";
		for ( std::size_t index = 0; index < operation.targets.size(); ++index )
		{
			output += " case ";
			output += decimal( index );
			output += "u: goto ";
			renderer.name( 'l', operation.targets[ index ].index );
			output += ';';
		}
		output += " default: break; }";
	}
}
