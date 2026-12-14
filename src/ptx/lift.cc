#include <kerneldec/ptx/lift.hh>

#include "decode/context.hh"
#include "lift/context.hh"
#include "lift/families.hh"
#include "lift/memory.hh"
#include "target.hh"

#include <algorithm>
#include <bit>
#include <limits>
#include <numeric>
#include <string>
#include <string_view>
#include <utility>

namespace kerneldec::ptx
{
	ir::width width_of( unsigned bits )
	{
		switch ( bits )
		{
		case 1:
			return ir::width::b1;
		case 8:
			return ir::width::b8;
		case 16:
			return ir::width::b16;
		case 32:
			return ir::width::b32;
		case 64:
			return ir::width::b64;
		case 128:
			return ir::width::b128;
		}
		std::unreachable();
	}

	lift_context::lift_context( const module& program, const entry& input, ir::kernel& output,
	    std::span<const std::optional<std::uint32_t>> functions,
	    std::span<const std::optional<std::uint32_t>> kernels, bool parameter_copies ) noexcept
	    : program_( program )
	    , input_( input )
	    , output_( output )
	    , functions_( functions )
	    , kernels_( kernels )
	    , parameter_copies_( parameter_copies )
	{
	}

	const module& lift_context::program() const noexcept
	{
		return program_;
	}

	const entry& lift_context::scope() const noexcept
	{
		return input_;
	}

	const variable_declaration& lift_context::symbol_declaration( symbol_id id ) const
	{
		return ptx::symbol_declaration( program_, input_, id );
	}

	memory_space lift_context::symbol_space( symbol_id id ) const
	{
		return symbol_declaration( id ).space;
	}

	std::uint64_t lift_context::symbol_bytes( symbol_id id ) const
	{
		const auto& declaration = symbol_declaration( id );
		return declaration.unsized ? 0 : variable_bytes( declaration );
	}

	std::optional<ir::variable_id> lift_context::parameter_variable( symbol_id id ) const
	{
		// An address-taken return formal is not a caller's staging variable.
		if ( symbol_space( id ) != memory_space::param
		    || ( local_result_ && id.index == input_.module_variables ) )
		{
			return std::nullopt;
		}
		return ir::variable_id{ bindings_[ id.index ] };
	}

	std::optional<std::uint32_t> lift_context::function_index( function_id id ) const
	{
		return id.index < functions_.size() ? functions_[ id.index ] : std::nullopt;
	}

	std::optional<std::uint32_t> lift_context::kernel_index( function_id id ) const
	{
		return id.index < kernels_.size() ? kernels_[ id.index ] : std::nullopt;
	}

	void lift_context::bind_symbols( std::vector<std::uint32_t> bindings )
	{
		bindings_ = std::move( bindings );
	}

	void lift_context::bind_parameters( std::vector<std::uint32_t> bases )
	{
		parameter_bases_ = std::move( bases );
	}

	std::uint32_t lift_context::parameter_base( parameter_id id ) const
	{
		return parameter_bases_[ id.index ];
	}

	std::uint64_t parameter_bytes( const parameter_declaration& value )
	{
		const auto elements = value.variadic || value.count ? value.count : value.lanes;
		return std::uint64_t{ value.type.bits / 8u } * elements;
	}

	std::vector<ir::width> parameter_chunks( std::uint64_t bytes )
	{
		std::vector<ir::width> result;
		if ( bytes == 0 )
		{
			return result;
		}
		result.reserve( static_cast<std::size_t>( ( bytes + 7 ) / 8 ) );
		for ( ; bytes > 8; bytes -= 8 )
		{
			result.push_back( ir::width::b64 );
		}
		result.push_back( width_of( static_cast<unsigned>( std::bit_ceil( bytes ) * 8 ) ) );
		return result;
	}

	ir::expression_id lift_context::local_formal( const parameter_declaration& formal )
	{
		// Match parameter_chunks, including its padded last value. The first
		// (widest) chunk may require more alignment than a flattened byte array.
		const auto bytes = static_cast<std::uint32_t>( parameter_bytes( formal ) );
		const auto tail = ( bytes - 1 ) % 8 + 1;
		const auto size = bytes - tail + std::bit_ceil( tail );
		const auto alignment = std::max( formal.alignment, std::min( size, 8u ) );
		const auto index = static_cast<std::uint32_t>(
		    program_.variables.size() + output_.memory_variables.size() );
		output_.memory_variables.push_back( { formal.name, ir::address_space::local, size,
		    alignment, false, {}, {}, formal.span } );
		return append( ir::width::b64, ir::symbol_address{ index } );
	}

	ir::expression_id lift_context::chunk_address( ir::expression_id base, std::uint32_t chunk )
	{
		return chunk == 0
		    ? base
		    : append( ir::width::b64, ir::add{ base, constant( 64, 8ull * chunk ) } );
	}

	// ISA 5.1.6.4: mov takes a .local address. Allocate once before any
	// label so repeated movs preserve earlier st.param writes.
	void lift_context::materialize_formals()
	{
		for ( const auto& instruction : input_.instructions )
		{
			const auto* move = std::get_if<move_value>( &instruction.operation );
			if ( !move )
			{
				continue;
			}
			const auto& source = move->source.value;
			if ( const auto* symbol = std::get_if<symbol_id>( &source ); symbol
			    && symbol->index == input_.module_variables && !local_result_
			    && !input_.results.empty() && !input_.results.front().reg )
			{
				// A .param return is the first body variable and the only result.
				local_result_ = local_formal( input_.results.front() );
			}
			const auto* id = std::get_if<parameter_id>( &source );
			// Leave invalid operands for the normal instruction diagnostics.
			if ( !id || id->index >= input_.parameters.size() )
			{
				continue;
			}
			const auto& formal = input_.parameters[ id->index ];
			if ( formal.reg || parameter_bytes( formal ) == 0 )
			{
				continue;
			}
			if ( local_inputs_.empty() )
			{
				local_inputs_.resize( input_.parameters.size() );
			}
			auto& local = local_inputs_[ id->index ];
			if ( local )
			{
				continue;
			}
			local = local_formal( formal );
			const auto first = parameter_base( *id );
			const auto count = ( parameter_bytes( formal ) + 7 ) / 8;
			for ( std::uint32_t chunk = 0; chunk < count; ++chunk )
			{
				const auto index = first + chunk;
				const auto value = append( output_.parameters[ index ].type,
				    ir::parameter_read{ { index } } );
				output_.statements.push_back( { {},
				    ir::store{ ir::address_space::local,
				        chunk_address( *local, chunk ), value } } );
			}
		}
	}

	// Expand backwards after staging so labels still precede the return loads.
	void lift_context::collect_local_result()
	{
		if ( !local_result_ )
		{
			return;
		}
		auto& body = output_.statements;
		const auto returns = []( const ir::statement& statement )
		{ return std::holds_alternative<ir::return_statement>( statement.operation ); };
		const bool fallthrough
		    = body.empty() || body.back().guard || !returns( body.back() );
		const auto exits
		    = static_cast<std::size_t>( std::ranges::count_if( body, returns ) )
		    + fallthrough;
		auto source = body.size();
		body.resize( source + exits * output_.results.size() );
		auto destination = body.size();
		const auto collect = [ & ]( std::optional<ir::predicate_guard> guard )
		{
			destination -= output_.results.size();
			for ( std::uint32_t chunk = 0; chunk < output_.results.size(); ++chunk )
			{
				const auto variable = output_.results[ chunk ];
				const auto address = chunk_address( *local_result_, chunk );
				const auto value = append( output_.variables[ variable.index ],
				    ir::load{ ir::address_space::local, address } );
				body[ destination + chunk ]
				    = { guard, ir::assign{ variable, value } };
			}
		};
		if ( fallthrough )
		{
			collect( {} );
		}
		while ( destination != source )
		{
			auto& statement = body[ --destination ];
			statement = std::move( body[ --source ] );
			if ( returns( statement ) )
			{
				collect( statement.guard );
			}
		}
	}

	void lift_context::allow_symbol_values( bool allowed ) noexcept
	{
		symbol_values_ = allowed;
	}

	namespace
	{
		bool variadic( const entry& function )
		{
			return !function.parameters.empty() && function.parameters.back().variadic;
		}

		bool has_arrays( const entry& function )
		{
			return std::ranges::any_of(
			           function.parameters, &parameter_declaration::flattened )
			    || std::ranges::any_of(
			        function.results, &parameter_declaration::flattened );
		}

		// Only external declarations require a diagnostic. Local functions with
		// unrepresentable layouts keep their internal chunk calling convention.
		const char* native_parameter_error(
		    const parameter_declaration& value, bool require_natural_alignment )
		{
			if ( value.reg )
			{
				return "'.reg' parameters of external functions are unsupported";
			}
			if ( value.variadic )
			{
				return "unsized parameters of external functions are unsupported";
			}
			const auto bytes = parameter_bytes( value );
			if ( value.flattened )
			{
				if ( value.alignment > 16
				    || !std::has_single_bit( value.alignment ) )
				{
					return "external array alignment must be 1, 2, 4, 8, or 16 "
					       "bytes";
				}
				if ( bytes % value.alignment != 0 )
				{
					return "external array size must be a multiple of its "
					       "alignment";
				}
				return nullptr;
			}
			if ( value.type.kind == type_class::predicate
			    || ( value.type.bits != 32 && value.type.bits != 64 ) )
			{
				return "external function parameters must be 32- or 64-bit "
				       "scalars: "
				       "NVCC passes narrower values as .b32";
			}
			if ( require_natural_alignment && value.alignment != bytes )
			{
				return "external scalar parameters must be naturally aligned";
			}
			return nullptr;
		}

		bool native_layout_supported( const entry& function, bool arrays )
		{
			const auto supported = [ arrays ]( const parameter_declaration& value )
			{ return !native_parameter_error( value, arrays ); };
			return function.results.size() <= 1
			    && std::ranges::all_of( function.results, supported )
			    && std::ranges::all_of( function.parameters, supported );
		}

		ir::external_signature array_layout( const entry& function )
		{
			const auto describe = []( const parameter_declaration& value )
			{
				return ir::parameter{
				    value.flattened ? ir::width::b8 : width_of( value.type.bits ),
				    static_cast<std::uint32_t>( parameter_bytes( value ) ),
				    value.alignment };
			};
			ir::external_signature layout;
			layout.parameters.reserve( function.parameters.size() );
			for ( const auto& parameter : function.parameters )
			{
				layout.parameters.push_back( describe( parameter ) );
			}
			if ( !function.results.empty() )
			{
				layout.result = describe( function.results.front() );
			}
			return layout;
		}

		bool compatible( scalar_type actual, scalar_type expected, bool relaxed )
		{
			if ( expected.kind == type_class::predicate
			    || actual.kind == type_class::predicate )
			{
				return actual.kind == expected.kind;
			}
			// `.b128` registers take part only in `.b128` operations, never resized.
			if ( actual.bits == 128 || expected.bits == 128 )
			{
				return actual.bits == expected.bits;
			}
			const bool sized
			    = relaxed ? actual.bits >= expected.bits : actual.bits == expected.bits;
			switch ( expected.kind )
			{
			case type_class::bit:
				return sized;
			case type_class::unsigned_integer:
			case type_class::signed_integer:
				return ( actual.kind == type_class::bit
				           || actual.kind == type_class::unsigned_integer
				           || actual.kind == type_class::signed_integer )
				    && sized;
			case type_class::floating_point:
			case type_class::brain_float:
			case type_class::half_pair:
			case type_class::brain_float_pair:
				return actual.kind == expected.kind
				    ? actual.bits == expected.bits
				    : actual.kind == type_class::bit && sized;
			case type_class::predicate:
				break;
			}
			std::unreachable();
		}

		std::string register_requirement(
		    operand_role role, scalar_type expected, bool relaxed )
		{
			const auto bits = std::to_string( expected.bits );
			if ( expected.kind == type_class::predicate )
			{
				return "expected a .pred register";
			}
			if ( role == operand_role::address )
			{
				return "expected a 64-bit address register";
			}
			switch ( expected.kind )
			{
			case type_class::bit:
				return relaxed ? "expected a register of at least " + bits + " bits"
				               : "expected a " + bits + "-bit register";
			case type_class::floating_point:
				return relaxed ? "expected a " + bits
				        + "-bit floating-point register or a bit-size register of "
				          "at least "
				        + bits + " bits"
				               : "expected a " + bits
				        + "-bit floating-point or bit-size register";
			case type_class::brain_float:
			case type_class::half_pair:
			case type_class::brain_float_pair:
				return relaxed ? "expected a ." + type_name( expected )
				        + " register or a bit-size register of at least " + bits
				        + " bits"
				               : "expected a ." + type_name( expected ) + " or "
				        + bits + "-bit bit-size register";
			default:
				return relaxed
				    ? "expected an integer or bit-size register of at least " + bits
				        + " bits"
				    : "expected a " + bits + "-bit integer or bit-size register";
			}
		}
	}

	bool native_call_parameter( const parameter_declaration& value )
	{
		return !native_parameter_error( value, true );
	}

	bool native_array_abi( const entry& function )
	{
		return has_arrays( function ) && native_layout_supported( function, true );
	}

	check_result lift_context::check_register(
	    register_operand operand, operand_role role, scalar_type expected ) const
	{
		if ( operand.id.index >= input_.registers.size() )
		{
			return std::unexpected(
			    diagnostic{ operand.span, "register ID is out of range" } );
		}
		const bool relaxed = role == operand_role::relaxed_source
		    || role == operand_role::relaxed_destination
		    || role == operand_role::conversion_source;
		if ( compatible( input_.registers[ operand.id.index ].type, expected, relaxed ) )
		{
			return {};
		}
		return std::unexpected(
		    diagnostic{ operand.span, register_requirement( role, expected, relaxed ) } );
	}

	check_result lift_context::check_operand(
	    const register_operand& value, operand_role role, scalar_type expected ) const
	{
		return check_register( value, role, expected );
	}

	check_result lift_context::check_operand(
	    const operand& value, operand_role role, scalar_type expected ) const
	{
		if ( const auto* reg = std::get_if<register_id>( &value.value ) )
		{
			return check_register( { *reg, value.span }, role, expected );
		}
		if ( const auto* parameter = std::get_if<parameter_id>( &value.value ) )
		{
			if ( parameter->index >= input_.parameters.size() )
			{
				return failure( value.span, "parameter ID is out of range" );
			}
			if ( input_.kind == entry_kind::function
			    && ( !symbol_values_ || input_.parameters[ parameter->index ].reg ) )
			{
				return failure(
				    value.span, "device function .param addresses require mov" );
			}
			const auto& formal = input_.parameters[ parameter->index ];
			if ( formal.variadic && formal.count == 0 )
			{
				return failure( value.span,
				    "cannot take the address of an unsized parameter omitted "
				    "at every call" );
			}
			if ( role == operand_role::address )
			{
				return expected.bits == 64
				    ? check_result{}
				    : failure( value.span, "expected a 64-bit address register" );
			}
			if ( !symbol_values_ )
			{
				return failure( value.span,
				    "parameter operands are only supported by mov and cvta" );
			}
			if ( !type_sets::data_types.contains( expected ) )
			{
				return failure( value.span,
				    "parameter addresses require an integer or bit-size type of at "
				    "least "
				    "16 bits" );
			}
			return {};
		}
		if ( const auto* element = std::get_if<address_operand>( &value.value ) )
		{
			if ( auto checked = check_operand( *element, operand_role::address,
			         { type_class::unsigned_integer, 64 } );
			    !checked )
			{
				return checked;
			}
			return check_operand(
			    operand{ std::get<symbol_id>( element->base ), value.span }, role,
			    expected );
		}
		if ( const auto* symbol = std::get_if<symbol_id>( &value.value ) )
		{
			if ( symbol->index >= input_.module_variables + input_.variables.size() )
			{
				return failure( value.span, "symbol ID is out of range" );
			}
			if ( symbol_space( *symbol ) == memory_space::param )
			{
				if ( !symbol_values_ || !local_result_
				    || symbol->index != input_.module_variables )
				{
					return failure( value.span,
					    "parameter variables can only be accessed with "
					    "ld.param and "
					    "st.param" );
				}
				if ( program_.header.version_major < 6 )
				{
					return failure( value.span,
					    "return parameter addresses require PTX 6.0 or newer" );
				}
				if ( !type_sets::data_types.contains( expected ) )
				{
					return failure( value.span,
					    "parameter addresses require an integer or bit-size "
					    "type "
					    "of at least 16 bits" );
				}
				return {};
			}
			if ( role == operand_role::address )
			{
				return expected.bits == 64
				    ? check_result{}
				    : failure( value.span, "expected a 64-bit address register" );
			}
			if ( !symbol_values_ )
			{
				return failure( value.span,
				    "variable operands are only supported by mov and cvta" );
			}
			if ( !type_sets::data_types.contains( expected ) )
			{
				return failure( value.span,
				    "variable addresses require an integer or bit-size type of at "
				    "least 16 bits" );
			}
			return {};
		}
		if ( const auto* function = std::get_if<function_id>( &value.value ) )
		{
			if ( !symbol_values_ )
			{
				return failure(
				    value.span, "function addresses are only supported by mov" );
			}
			if ( function->index >= program_.entries.size() )
			{
				return failure( value.span, "function ID is out of range" );
			}
			if ( expected.bits != 64 || !type_sets::data_types.contains( expected ) )
			{
				return failure( value.span,
				    "function addresses require a 64-bit integer or bit-size "
				    "type" );
			}
			if ( program_.entries[ function->index ].kind == entry_kind::kernel )
			{
				// ISA 6.4.4: kernel addresses (for launches from the GPU) need PTX 3.1.
				const auto& header = program_.header;
				if ( std::pair( header.version_major, header.version_minor )
				    < std::pair( 3u, 1u ) )
				{
					return failure( value.span,
					    "kernel addresses require PTX 3.1 or newer" );
				}
				if ( !kernel_index( *function ) )
				{
					return failure( value.span,
					    "kernel '" + program_.entries[ function->index ].name
					        + "' has no definition in this module" );
				}
				return {};
			}
			if ( variadic( program_.entries[ function->index ] ) )
			{
				return failure( value.span,
				    "taking the address of a variadic function is unsupported" );
			}
			if ( !function_index( *function ) )
			{
				return failure( value.span,
				    "function '" + program_.entries[ function->index ].name
				        + "' has no definition in this module" );
			}
			return {};
		}
		return check_literal( value, expected );
	}

	check_result lift_context::check_literal( const operand& value, scalar_type expected )
	{
		const auto kind = std::get<immediate>( value.value ).kind;
		if ( expected.kind == type_class::brain_float
		    || expected.kind == type_class::half_pair
		    || expected.kind == type_class::brain_float_pair )
		{
			return failure( value.span,
			    "literal operands of type ." + type_name( expected )
			        + " are unsupported" );
		}
		if ( expected.kind == type_class::floating_point )
		{
			if ( expected.bits != 32 && expected.bits != 64 )
			{
				return failure( value.span,
				    "literal operands of type ." + type_name( expected )
				        + " are unsupported" );
			}
			if ( kind == literal_kind::integer )
			{
				return failure( value.span,
				    "integer literals cannot be used as floating-point operands" );
			}
			if ( expected.bits == 64 && kind == literal_kind::single_precision_bits )
			{
				return failure( value.span,
				    "single-precision hexadecimal literal is ambiguous in a .f64 "
				    "context" );
			}
			return {};
		}
		if ( kind == literal_kind::integer )
		{
			return {};
		}
		if ( expected.kind != type_class::bit )
		{
			return failure( value.span,
			    "floating-point literals require a floating-point or bit-size "
			    "instruction type" );
		}
		if ( expected.bits != ( kind == literal_kind::single_precision_bits ? 32 : 64 ) )
		{
			return failure( value.span,
			    "floating-point literal does not match the "
			        + std::to_string( expected.bits ) + "-bit operand size" );
		}
		return {};
	}

	check_result lift_context::check_index( const array_index& element ) const
	{
		const auto& index = element.index;
		if ( index.id.index >= input_.registers.size() )
		{
			return failure( index.span, "register ID is out of range" );
		}
		if ( !is_integer_or_bit( register_type( index.id ) ) )
		{
			return failure( index.span,
			    "array indexes must be integer or bit-size registers of at most 64 "
			    "bits" );
		}
		return {};
	}

	check_result lift_context::check_operand(
	    const address_operand& value, operand_role role, scalar_type expected ) const
	{
		if ( role == operand_role::parameter )
		{
			return check_parameter_range( value, expected.bits / 8u );
		}
		if ( const auto* symbol = std::get_if<symbol_id>( &value.base ) )
		{
			if ( symbol->index >= input_.module_variables + input_.variables.size() )
			{
				return failure( value.base_span, "symbol ID is out of range" );
			}
			if ( symbol_space( *symbol ) == memory_space::param )
			{
				return failure( value.base_span,
				    "parameter variables can only be accessed with ld.param and "
				    "st.param" );
			}
			return value.element ? check_index( *value.element ) : check_result{};
		}
		const auto* reg = std::get_if<register_id>( &value.base );
		if ( !reg )
		{
			return std::unexpected(
			    diagnostic{ value.base_span, "expected a 64-bit address register" } );
		}
		if ( auto checked = check_register( { *reg, value.base_span },
		         operand_role::address, { type_class::unsigned_integer, 64 } );
		    !checked )
		{
			return checked;
		}
		if ( value.offset < std::numeric_limits<std::int32_t>::min()
		    || value.offset > std::numeric_limits<std::int32_t>::max() )
		{
			return std::unexpected(
			    diagnostic{ value.span, "address offset exceeds 32 bits" } );
		}
		return {};
	}

	check_result lift_context::check_parameter_range(
	    const address_operand& value, std::uint64_t size ) const
	{
		// ISA 9.7.10.8: ::entry may also address an explicitly passed kernel
		// parameter pointer inside a device function. Call slots belong to ::func.
		const bool entry = std::holds_alternative<register_id>( value.base )
		    || ( input_.kind == entry_kind::kernel
		        && std::holds_alternative<parameter_id>( value.base ) );
		if ( value.window == parameter_window::entry && !entry )
		{
			return failure( value.base_span, "expected a kernel parameter address" );
		}
		if ( value.window == parameter_window::function && entry )
		{
			return failure(
			    value.base_span, "expected a device function parameter address" );
		}
		std::uint64_t bytes{};
		std::uint32_t alignment{};
		if ( const auto* symbol = std::get_if<symbol_id>( &value.base ) )
		{
			if ( symbol->index >= input_.module_variables + input_.variables.size() )
			{
				return failure( value.base_span, "symbol ID is out of range" );
			}
			if ( symbol_space( *symbol ) != memory_space::param )
			{
				return failure( value.base_span, "expected a parameter address" );
			}
			bytes = symbol_bytes( *symbol );
			alignment = symbol_declaration( *symbol ).alignment;
		}
		else if ( const auto* parameter = std::get_if<parameter_id>( &value.base ) )
		{
			if ( parameter->index >= input_.parameters.size() )
			{
				return failure( value.base_span, "parameter ID is out of range" );
			}
			bytes = parameter_bytes( input_.parameters[ parameter->index ] );
			alignment = input_.parameters[ parameter->index ].alignment;
			if ( value.element )
			{
				if ( input_.kind == entry_kind::function )
				{
					// On sm_120 ptxas reads the first element even with a nonzero
					// register index. A constant index takes the normal byte-offset path.
					return failure( value.element->index.span,
					    "register indexes into device function parameters "
					    "are unsupported" );
				}
				if ( auto checked = check_index( *value.element ); !checked )
				{
					return checked;
				}
			}
		}
		else
		{
			if ( input_.kind != entry_kind::kernel
			    && value.window != parameter_window::entry )
			{
				return failure( value.base_span,
				    "register addresses of parameters are only supported in "
				    "kernels" );
			}
			return check_operand(
			    value, operand_role::address, { type_class::unsigned_integer, 64 } );
		}
		if ( value.offset < 0 || size > bytes
		    || static_cast<std::uint64_t>( value.offset ) > bytes - size )
		{
			return failure(
			    value.base_span, "parameter load is outside the declared parameter" );
		}
		// ISA 9.7.10.8/11: a 16-byte access needs natural alignment even when
		// the by-value representation uses two 8-byte chunks.
		const bool chunked = bytes > 8
		    && ( std::holds_alternative<symbol_id>( value.base )
		        || input_.kind == entry_kind::function );
		if ( chunked
		    && ( static_cast<std::uint64_t>( value.offset ) % size != 0
		        || ( size == 16 && alignment < 16 ) ) )
		{
			return failure( value.base_span,
			    "misaligned access to a .param aggregate (undefined in the ISA)" );
		}
		return {};
	}

	check_result lift_context::check_operand(
	    const label_operand& value, operand_role, scalar_type ) const
	{
		if ( value.id.index >= input_.labels.size() )
		{
			return std::unexpected(
			    diagnostic{ value.span, "label ID is out of range" } );
		}
		return {};
	}

	check_result lift_context::check_operand(
	    const special_register_operand&, operand_role, scalar_type ) const
	{
		return {};
	}

	scalar_type lift_context::register_type( register_id id ) const
	{
		return input_.registers[ id.index ].type;
	}

	ir::width lift_context::expression_width( ir::expression_id id ) const
	{
		return output_.expressions[ id.index ].type;
	}

	ir::expression_id lift_context::append( ir::width type, ir::expression_operation operation )
	{
		const ir::expression_id id{
		    static_cast<std::uint32_t>( output_.expressions.size() ) };
		output_.expressions.push_back( { type, std::move( operation ) } );
		return id;
	}

	ir::expression_id lift_context::constant( unsigned bits, std::uint64_t value )
	{
		if ( bits < 64 )
		{
			value &= ( std::uint64_t{ 1 } << bits ) - 1;
		}
		return append( width_of( bits ), ir::constant{ value } );
	}

	ir::expression_id lift_context::resize(
	    ir::expression_id value, unsigned bits, bool signed_type )
	{
		const auto from = ir::bit_count( expression_width( value ) );
		if ( from == bits )
		{
			return value;
		}
		if ( from > bits )
		{
			return append( width_of( bits ), ir::truncate{ value } );
		}
		if ( signed_type )
		{
			return append( width_of( bits ), ir::sign_extend{ value } );
		}
		return append( width_of( bits ), ir::zero_extend{ value } );
	}

	ir::expression_id lift_context::read_register( register_id id )
	{
		return append( output_.variables[ id.index ], ir::variable_read{ { id.index } } );
	}

	ir::expression_id lift_context::read_variable( ir::variable_id id )
	{
		return append( output_.variables[ id.index ], ir::variable_read{ id } );
	}

	ir::expression_id lift_context::symbol_address( symbol_id id )
	{
		if ( local_result_ && id.index == input_.module_variables )
		{
			return *local_result_;
		}
		return append( ir::width::b64, ir::symbol_address{ bindings_[ id.index ] } );
	}

	ir::expression_id lift_context::function_address( function_id id )
	{
		if ( const auto kernel = kernel_index( id ) )
		{
			return append( ir::width::b64, ir::function_address{ *kernel, true } );
		}
		return append( ir::width::b64, ir::function_address{ *function_index( id ) } );
	}

	ir::expression_id lift_context::parameter_address( parameter_id id )
	{
		if ( input_.kind == entry_kind::function )
		{
			return *local_inputs_[ id.index ];
		}
		output_.parameters[ id.index ].grid_constant = !parameter_copies_;
		return append( ir::width::b64, ir::parameter_address{ { id.index } } );
	}

	bool lift_context::parameter_copies() const noexcept
	{
		return parameter_copies_;
	}

	ir::expression_id lift_context::read_operand( const operand& operand, unsigned bits )
	{
		if ( const auto* reg = std::get_if<register_id>( &operand.value ) )
		{
			return resize( read_register( *reg ), bits );
		}
		if ( const auto* element = std::get_if<address_operand>( &operand.value ) )
		{
			return resize( read_address( *element ), bits );
		}
		if ( const auto* symbol = std::get_if<symbol_id>( &operand.value ) )
		{
			return resize( symbol_address( *symbol ), bits );
		}
		if ( const auto* function = std::get_if<function_id>( &operand.value ) )
		{
			return resize( function_address( *function ), bits );
		}
		if ( const auto* parameter = std::get_if<parameter_id>( &operand.value ) )
		{
			return resize( parameter_address( *parameter ), bits );
		}
		const auto value = std::get<immediate>( operand.value ).value;
		if ( bits == 128 )
		{
			// The 64-bit representation is zero-extended even for -1 (sm_120).
			return append( ir::width::b128,
			    ir::wide_pack{ { constant( 64, value ), constant( 64, 0 ) } } );
		}
		return constant( bits, bits == 1 ? std::uint64_t{ value != 0 } : value );
	}

	read_result lift_context::read_operand( const operand& operand, scalar_type type )
	{
		if ( const auto* reg = std::get_if<register_id>( &operand.value ) )
		{
			return resize( read_register( *reg ), type.bits );
		}
		if ( const auto* element = std::get_if<address_operand>( &operand.value ) )
		{
			return resize( read_address( *element ), type.bits );
		}
		if ( const auto* symbol = std::get_if<symbol_id>( &operand.value ) )
		{
			return resize( symbol_address( *symbol ), type.bits );
		}
		if ( const auto* function = std::get_if<function_id>( &operand.value ) )
		{
			return resize( function_address( *function ), type.bits );
		}
		if ( const auto* parameter = std::get_if<parameter_id>( &operand.value ) )
		{
			return resize( parameter_address( *parameter ), type.bits );
		}
		if ( auto checked = check_literal( operand, type ); !checked )
		{
			return std::unexpected( std::move( checked.error() ) );
		}
		const auto [ value, kind ] = std::get<immediate>( operand.value );
		if ( type.kind != type_class::floating_point )
		{
			return read_operand( operand, type.bits );
		}
		if ( type.bits == 32 )
		{
			return constant( 32,
			    kind == literal_kind::single_precision_bits
			        ? value
			        : round_to_single( value ) );
		}
		return constant( 64, value );
	}

	read_result lift_context::read_tensor_map_parameter( const address_operand& address )
	{
		// ISA 5.5.8: a tensor map is a 128-byte descriptor in the kernel parameter
		// window, never a device-function argument or a staged call variable.
		if ( std::holds_alternative<symbol_id>( address.base )
		    || ( input_.kind != entry_kind::kernel
		        && std::holds_alternative<parameter_id>( address.base ) ) )
		{
			return failure( address.base_span, "expected a kernel tensor-map address" );
		}
		if ( const auto* parameter = std::get_if<parameter_id>( &address.base ) )
		{
			if ( auto checked = check_parameter_range( address, 128 ); !checked )
			{
				return std::unexpected( checked.error() );
			}
			if ( input_.parameters[ parameter->index ].alignment < 64
			    || address.offset % 64 != 0 )
			{
				return failure( address.span,
				    "tensor map requires a 64-byte-aligned parameter address" );
			}
		}
		else if ( auto checked = check_operand( address, operand_role::address,
		              { type_class::unsigned_integer, 64 } );
		    !checked )
		{
			return std::unexpected( checked.error() );
		}
		return read_address( address );
	}

	ir::expression_id lift_context::read_address( const address_operand& address )
	{
		const auto* symbol = std::get_if<symbol_id>( &address.base );
		const auto* parameter = std::get_if<parameter_id>( &address.base );
		auto value = symbol ? symbol_address( *symbol )
		    : parameter     ? parameter_address( *parameter )
		                    : read_register( std::get<register_id>( address.base ) );
		if ( address.offset != 0 )
		{
			const auto offset
			    = constant( 64, static_cast<std::uint64_t>( address.offset ) );
			value = append( ir::width::b64, ir::add{ value, offset } );
		}
		if ( address.element )
		{
			const auto& element = *address.element;
			auto index = resize( read_register( element.index.id ), 32,
			    is_signed( register_type( element.index.id ) ) );
			if ( element.addend != 0 )
			{
				index = append( ir::width::b32,
				    ir::add{ index, constant( 32, element.addend ) } );
			}
			const auto scaled = append(
			    ir::width::b32, ir::multiply{ index, constant( 32, element.scale ) } );
			value = append( ir::width::b64,
			    ir::add{ value, append( ir::width::b64, ir::zero_extend{ scaled } ) } );
		}
		return value;
	}

	ir::expression_id lift_context::read_parameter(
	    const address_operand& address, std::int64_t extra_offset, unsigned bits )
	{
		const auto* parameter = std::get_if<parameter_id>( &address.base );
		const bool local = parameter && !local_inputs_.empty()
		    && local_inputs_[ parameter->index ].has_value();
		if ( local || address.element
		    || std::holds_alternative<register_id>( address.base ) )
		{
			auto location = read_address( address );
			if ( extra_offset != 0 )
			{
				location = append( ir::width::b64,
				    ir::add{ location,
				        constant(
				            64, static_cast<std::uint64_t>( extra_offset ) ) } );
			}
			const auto space = local ? ir::address_space::local
			    : parameter_copies_  ? ir::address_space::generic
			                         : ir::address_space::param;
			return append( width_of( bits ), ir::load{ space, location } );
		}
		const auto offset = address.offset + extra_offset;
		const auto first = parameter
		    ? parameter_base( *parameter )
		    : parameter_variable( std::get<symbol_id>( address.base ) )->index;
		if ( parameter && output_.parameters[ first ].aggregate() )
		{
			return append( width_of( bits ),
			    ir::parameter_load{ { first }, static_cast<std::uint32_t>( offset ) } );
		}
		const auto chunk = first + static_cast<std::uint32_t>( offset / 8 );
		auto value = parameter
		    ? append( output_.parameters[ chunk ].type, ir::parameter_read{ { chunk } } )
		    : read_variable( { chunk } );
		if ( offset % 8 != 0 )
		{
			const auto amount
			    = constant( 32, static_cast<std::uint64_t>( offset % 8 ) * 8 );
			value = append(
			    expression_width( value ), ir::shift_right_logical{ value, amount } );
		}
		return resize( value, bits );
	}

	// Natural alignment guarantees multi-chunk stores overwrite whole chunks.
	lower_result lift_context::store_parameter(
	    const address_operand& address, std::span<const ir::expression_id> values )
	{
		const auto* symbol = std::get_if<symbol_id>( &address.base );
		if ( symbol && local_result_ && symbol->index == input_.module_variables )
		{
			const auto bits = ir::bit_count( expression_width( values.front() ) );
			if ( values.size() == 1 && bits != 128 )
			{
				return ir::store{ ir::address_space::local, read_address( address ),
				    values.front() };
			}
			if ( auto checked
			    = check_parameter_range( address, values.size() * bits / 8 );
			    !checked )
			{
				return std::unexpected( std::move( checked.error() ) );
			}
			ir::vector_store store{ ir::address_space::local, {}, {},
			    ir::memory_type::bits, static_cast<std::uint8_t>( values.size() ),
			    read_address( address ) };
			std::ranges::copy( values, store.values.begin() );
			return store;
		}
		const auto variable = symbol ? parameter_variable( *symbol ) : std::nullopt;
		if ( !variable )
		{
			return failure( address.base_span, "input parameters are read-only" );
		}
		const auto declared = symbol_bytes( *symbol ) * 8;
		ir::assign_elements chunks{};
		auto offset = address.offset;
		for ( const auto value : values )
		{
			const auto size = ir::bit_count( expression_width( value ) );
			if ( offset < 0
			    || static_cast<std::uint64_t>( offset ) * 8 + size > declared )
			{
				return failure( address.base_span,
				    "parameter store is outside the declared parameter" );
			}
			const ir::variable_id destination{
			    variable->index + static_cast<std::uint32_t>( offset / 8 ) };
			if ( size == 128 )
			{
				chunks.count = 2;
				chunks.destinations[ 0 ] = destination;
				chunks.destinations[ 1 ] = { destination.index + 1 };
				chunks.values[ 0 ]
				    = append( ir::width::b64, ir::wide_half{ value, false } );
				chunks.values[ 1 ]
				    = append( ir::width::b64, ir::wide_half{ value, true } );
				return chunks;
			}
			const auto type = output_.variables[ destination.index ];
			const auto bits = ir::bit_count( type );
			if ( chunks.count == 0
			    || chunks.destinations[ chunks.count - 1 ].index != destination.index )
			{
				chunks.destinations[ chunks.count ] = destination;
				chunks.values[ chunks.count ] = read_variable( destination );
				++chunks.count;
			}
			auto& whole = chunks.values[ chunks.count - 1 ];
			if ( size == bits )
			{
				whole = value;
			}
			else
			{
				const auto shift = static_cast<unsigned>( offset % 8 ) * 8;
				auto placed = resize( value, bits );
				if ( shift != 0 )
				{
					placed = append(
					    type, ir::shift_left{ placed, constant( 32, shift ) } );
				}
				const auto kept = constant(
				    bits, ~( ( ( std::uint64_t{ 1 } << size ) - 1 ) << shift ) );
				whole = append( type,
				    ir::bitwise_or{
				        append( type, ir::bitwise_and{ whole, kept } ), placed } );
			}
			offset += size / 8;
		}
		if ( chunks.count == 1 )
		{
			return ir::assign{ chunks.destinations[ 0 ], chunks.values[ 0 ] };
		}
		return chunks;
	}

	ir::variable_id lift_context::hidden_variable( hidden_kind kind )
	{
		auto& slot = hidden_[ std::to_underlying( kind ) ];
		if ( !slot )
		{
			slot = ir::variable_id{
			    static_cast<std::uint32_t>( output_.variables.size() ) };
			switch ( kind )
			{
			case hidden_kind::carry_flag:
				output_.variables.push_back( ir::width::b1 );
				break;
			}
		}
		return *slot;
	}

	ir::statement_operation lift_context::assign(
	    register_id destination, ir::expression_id value )
	{
		return ir::assign{ { destination.index }, value };
	}

	ir::statement_operation lift_context::assign_relaxed(
	    register_id destination, ir::expression_id value, scalar_type type )
	{
		return assign( destination,
		    resize( value, register_type( destination ).bits, is_signed( type ) ) );
	}

	std::unexpected<diagnostic> lift_context::failure( source_span span, std::string message )
	{
		return std::unexpected( diagnostic{ span, std::move( message ) } );
	}

	namespace
	{
		check_result check_architecture(
		    const isa_version version, const target_option& value, const target*& selected )
		{
			selected = find_target( value.name );
			if ( !selected )
			{
				return lift_context::failure(
				    value.span, "unsupported target '" + value.name + "'" );
			}
			if ( version < selected->introduced )
			{
				return lift_context::failure( value.span,
				    "target '" + value.name + "' requires PTX "
				        + std::to_string( selected->introduced.major ) + "."
				        + std::to_string( selected->introduced.minor )
				        + " or newer" );
			}
			if ( !selected->renamed_to.empty() && version >= isa_version{ 9, 0 } )
			{
				return lift_context::failure( value.span,
				    "target '" + value.name + "' was renamed to '"
				        + std::string( selected->renamed_to ) + "' in PTX 9.0" );
			}
			return {};
		}

		// ISA 11.1.2/11.1.3. Consecutive `.target` directives combine; ptxas compiles for the
		// last architecture and rejects conflicting texturing modes.
		std::expected<const target*, diagnostic> check_header( const module_header& header )
		{
			const isa_version version{ header.version_major, header.version_minor };
			if ( version > isa_version{ 9, 5 } )
			{
				return std::unexpected( diagnostic{ header.version_span,
				    "PTX versions newer than 9.5 are unsupported" } );
			}
			if ( version < isa_version{ 2, 3 } )
			{
				return std::unexpected( diagnostic{ header.version_span,
				    "64-bit module addressing requires PTX 2.3 or newer" } );
			}
			const target* selected = nullptr;
			for ( const auto& architecture : header.architectures )
			{
				if ( auto checked
				    = check_architecture( version, architecture, selected );
				    !checked )
				{
					return std::unexpected( std::move( checked.error() ) );
				}
			}
			const target_option* texturing = nullptr;
			for ( const auto& option : header.target_options )
			{
				// debug only announces DWARF sections. Unified texturing is the
				// default; independent mode matters only for texture instructions.
				if ( option.name == "texmode_unified"
				    || option.name == "texmode_independent" )
				{
					if ( version < isa_version{ 1, 5 } )
					{
						return std::unexpected( diagnostic{ option.span,
						    "texturing modes require PTX 1.5 or newer" } );
					}
					if ( texturing && texturing->name != option.name )
					{
						return std::unexpected( diagnostic{ option.span,
						    "conflicting texturing modes '"
						        + texturing->name + "' and '" + option.name
						        + "'" } );
					}
					texturing = &option;
				}
				else if ( option.name == "map_f64_to_f32" )
				{
					// map_f64_to_f32 requires pre-sm_13 targets that ptxas no longer assembles.
					return std::unexpected( diagnostic{ option.span,
					    "'map_f64_to_f32' is only valid for sm_1x targets, "
					    "which ptxas no "
					    "longer supports" } );
				}
				else if ( option.name != "debug" )
				{
					return std::unexpected( diagnostic{ option.span,
					    "unsupported target option '" + option.name + "'" } );
				}
			}
			// Neither ptxas 13.x nor NVCC supports the 32-bit device ABI.
			if ( header.address_size != 64 )
			{
				return std::unexpected( diagnostic{
				    header.address_size_span.value_or( header.target_span ),
				    "64-bit module addressing is required: ptxas no longer "
				    "assembles "
				    "32-bit addressing" } );
			}
			return selected;
		}

		// The PTX 8.3 storage rule also covers unused declarations and call prototypes.
		check_result check_storage_version( const module& input )
		{
			const auto check = []( const auto& declarations ) -> check_result
			{
				for ( const auto& value : declarations )
				{
					if ( value.type.bits == 128 )
					{
						return lift_context::failure( value.span,
						    "'.b128' storage requires PTX 8.3 or newer" );
					}
				}
				return {};
			};
			if ( auto checked = check( input.variables ); !checked )
			{
				return checked;
			}
			for ( const auto& entry : input.entries )
			{
				// Device .param results are also body variables.
				if ( auto checked = check( entry.variables ); !checked )
				{
					return checked;
				}
				if ( auto checked = check( entry.parameters ); !checked )
				{
					return checked;
				}
				for ( const auto& prototype : entry.prototypes )
				{
					if ( auto checked = check( prototype.results ); !checked )
					{
						return checked;
					}
					if ( auto checked = check( prototype.parameters );
					    !checked )
					{
						return checked;
					}
				}
			}
			return {};
		}

		ir::address_space address_space_of( memory_space space )
		{
			switch ( space )
			{
			case memory_space::shared:
				return ir::address_space::shared;
			case memory_space::local:
				return ir::address_space::local;
			case memory_space::constant:
				return ir::address_space::constant;
			default:
				return ir::address_space::global;
			}
		}

		check_result check_variable_attributes(
		    const variable_declaration& value, isa_version version, unsigned architecture )
		{
			const bool managed = value.managed;
			if ( !managed && !value.unified )
			{
				return {};
			}
			const auto span = value.attribute_span;
			if ( version < ( managed ? isa_version{ 4, 0 } : isa_version{ 8, 0 } ) )
			{
				return lift_context::failure( span,
				    managed ? "'.managed' requires PTX 4.0 or newer"
				            : "'.unified' requires PTX 8.0 or newer" );
			}
			if ( architecture < ( managed ? 30u : 90u ) )
			{
				return lift_context::failure( span,
				    managed ? "'.managed' requires sm_30 or newer"
				            : "'.unified' requires sm_90 or newer" );
			}
			if ( value.space != memory_space::global )
			{
				return lift_context::failure( span,
				    managed ? "'.managed' requires a .global variable"
				            : "'.unified' requires a .global variable" );
			}
			// Managed storage follows ordinary global linkage and can hold static
			// addresses. Only the address of managed storage is not a CUDA constant.
			if ( managed )
			{
				return {};
			}
			if ( value.linkage != linkage_kind::none || value.external )
			{
				return lift_context::failure(
				    span, "only private .global definitions support '.unified'" );
			}
			if ( !value.addresses.empty() )
			{
				return lift_context::failure( value.addresses.front().span,
				    "addresses in a .unified initializer are unsupported" );
			}
			return {};
		}

		ir::memory_variable to_memory_variable( const variable_declaration& value )
		{
			return { value.name, address_space_of( value.space ),
			    value.unsized ? 0u
			                  : static_cast<std::uint32_t>( variable_bytes( value ) ),
			    value.alignment, value.external, value.initializer, {}, value.span,
			    value.unified, value.managed, value.linkage == linkage_kind::none };
		}

		// ISA 5.4.4: address targets must belong to this module (.extern
		// functions count). Only body-local variable IDs need remapping.
		std::expected<ir::memory_variable, diagnostic> to_initialized_variable(
		    const module& program, const variable_declaration& value, isa_version version,
		    std::span<const std::optional<std::uint32_t>> functions,
		    std::span<const std::optional<std::uint32_t>> kernels,
		    const entry* scope = nullptr, std::span<const std::uint32_t> variables = {} )
		{
			auto result = to_memory_variable( value );
			result.addresses.reserve( value.addresses.size() );
			for ( const auto& address : value.addresses )
			{
				if ( address.masked && version < isa_version{ 7, 1 } )
				{
					return lift_context::failure( address.span,
					    "mask() initializers require PTX 7.1 or newer" );
				}
				ir::initializer_address lowered{
				    static_cast<std::uint32_t>( address.offset ), 0, address.addend,
				    false };
				if ( const auto* function
				    = std::get_if<function_id>( &address.target ) )
				{
					const auto& entry = program.entries[ function->index ];
					if ( entry.kind == entry_kind::kernel )
					{
						if ( version < isa_version{ 3, 1 } )
						{
							return lift_context::failure( address.span,
							    "kernel addresses in initializers "
							    "require PTX 3.1 or "
							    "newer" );
						}
						if ( !kernels[ function->index ] )
						{
							return lift_context::failure( address.span,
							    "kernel '" + entry.name
							        + "' has no definition in this "
							          "module" );
						}
						lowered.kernel = true;
						lowered.target = *kernels[ function->index ];
					}
					else
					{
						if ( variadic( entry ) )
						{
							return lift_context::failure( address.span,
							    "taking the address of a variadic "
							    "function is unsupported" );
						}
						if ( !functions[ function->index ] )
						{
							return lift_context::failure( address.span,
							    "function '" + entry.name
							        + "' has no definition in this "
							          "module" );
						}
						lowered.function = true;
						lowered.target = *functions[ function->index ];
					}
				}
				else
				{
					const auto symbol = std::get<symbol_id>( address.target );
					const auto& target = scope
					    ? symbol_declaration( program, *scope, symbol )
					    : program.variables[ symbol.index ];
					if ( target.managed )
					{
						return lift_context::failure( address.span,
						    "a .managed variable address in an initializer "
						    "is unsupported" );
					}
					if ( target.unified )
					{
						return lift_context::failure( address.span,
						    "a .unified variable address in an initializer "
						    "is unsupported" );
					}
					lowered.target
					    = scope ? variables[ symbol.index ] : symbol.index;
				}
				result.addresses.push_back( lowered );
			}
			// NVCC 13.5 rejects a __constant__ initializer holding both a kernel and a
			// variable address ("dynamic initialization is not supported").
			const auto holds = [ & ]( auto predicate )
			{ return std::ranges::any_of( result.addresses, predicate ); };
			if ( value.space == memory_space::constant
			    && holds( []( const ir::initializer_address& a ) { return a.kernel; } )
			    && holds( []( const ir::initializer_address& a )
			        { return !a.kernel && !a.function; } ) )
			{
				return lift_context::failure( value.span,
				    "kernel and variable addresses in one .const initializer are "
				    "unsupported: NVCC cannot initialize that __constant__ "
				    "variable" );
			}
			return result;
		}

		// ISA 12.3 requires a closed call graph, which indirect calls cannot guarantee.
		check_result check_spilling( const module& program, source_span first )
		{
			const auto mode_error = [ & ]
			{
				return lift_context::failure( first,
				    "'enable_smem_spilling' requires whole-program compilation" );
			};
			const auto dynamic = []( const variable_declaration& variable )
			{ return variable.space == memory_space::shared && variable.unsized; };
			const auto shared_error = []( source_span span )
			{
				return lift_context::failure( span,
				    "'enable_smem_spilling' cannot "
				    "be combined with dynamic shared memory" );
			};
			for ( const auto& variable : program.variables )
			{
				if ( dynamic( variable ) )
				{
					return shared_error( first );
				}
				if ( variable.external && variable.space != memory_space::shared )
				{
					return mode_error();
				}
			}

			enum class visit : std::uint8_t
			{
				unseen,
				active,
				done,
			};
			struct frame
			{
				std::size_t entry_index;
				std::size_t next{};
			};
			std::vector<visit> state( program.entries.size() );
			std::vector<frame> stack;
			// Visit spilling kernels first so their callees get both kernel-specific
			// checks. Recursion and external linkage affect the entire compilation.
			for ( bool spilling : { true, false } )
			{
				for ( std::size_t i = 0; i < program.entries.size(); ++i )
				{
					const auto& root = program.entries[ i ];
					if ( root.linkage == linkage_kind::external )
					{
						return mode_error();
					}
					if ( root.enable_smem_spilling.has_value() != spilling
					    || state[ i ] == visit::done )
					{
						continue;
					}
					stack.push_back( { i } );
					while ( !stack.empty() )
					{
						auto& [ index, next ] = stack.back();
						const auto& value = program.entries[ index ];
						if ( next == 0 )
						{
							state[ index ] = visit::active;
							if ( spilling
							    && std::ranges::any_of(
							        value.variables, dynamic ) )
							{
								return shared_error(
								    *root.enable_smem_spilling );
							}
						}
						if ( next == value.instructions.size() )
						{
							state[ index ] = visit::done;
							stack.pop_back();
							continue;
						}
						const auto& op
						    = value.instructions[ next++ ].operation;
						if ( spilling
						    && std::holds_alternative<register_limit>(
						        op ) )
						{
							return lift_context::failure(
							    *root.enable_smem_spilling,
							    "'enable_smem_spilling' cannot be "
							    "combined with setmaxnreg" );
						}
						if ( cached_call_access( op ) )
						{
							return mode_error();
						}
						if ( const auto* site = std::get_if<call>( &op ) )
						{
							const auto* id = std::get_if<function_id>(
							    &site->callee.value );
							if ( !id || id->index >= state.size()
							    || state[ id->index ] == visit::active )
							{
								return mode_error();
							}
							if ( state[ id->index ] == visit::unseen )
							{
								stack.push_back( { id->index } );
							}
						}
					}
				}
			}
			return {};
		}

		class entry_lifter
		{
		public:
			entry_lifter( const module& program, const entry& input,
			    isa_version version, unsigned architecture,
			    std::span<const std::optional<std::uint32_t>> functions,
			    std::span<const std::optional<std::uint32_t>> kernels )
			    : program_( program )
			    , input_( input )
			    , version_( version )
			    , architecture_( architecture )
			    , functions_( functions )
			    , kernels_( kernels )
			    , context_( program, input, output_, functions, kernels,
			          input.kind == entry_kind::kernel && architecture < 70 )
			{
			}

			std::expected<ir::kernel, diagnostic> run()
			{
				for ( const auto& label : input_.labels )
				{
					if ( label.instruction_index > input_.instructions.size() )
					{
						return std::unexpected( diagnostic{ label.span,
						    "label instruction index is out of range" } );
					}
				}
				const bool function = input_.kind == entry_kind::function;
				if ( function && architecture_ < 20 )
				{
					return std::unexpected( diagnostic{ input_.name_span,
					    "device functions require sm_20 or newer" } );
				}
				output_.name = input_.name;
				output_.name_span = input_.name_span;
				if ( input_.results.size() > 1
				    && std::ranges::any_of( input_.results,
				        []( const parameter_declaration& value )
				        { return !value.reg; } ) )
				{
					return std::unexpected(
					    diagnostic{ input_.results.front().span,
					        "multiple return parameters require the .reg state "
					        "space" } );
				}
				if ( auto lowered = lift_parameters(); !lowered )
				{
					return std::unexpected( std::move( lowered.error() ) );
				}
				if ( function )
				{
					const bool arrays = has_arrays( input_ );
					const bool visible
					    = input_.linkage == linkage_kind::visible;
					if ( ( arrays || visible )
					    && native_layout_supported( input_, arrays ) )
					{
						output_.exported = visible;
						if ( arrays )
						{
							output_.external_abi
							    = array_layout( input_ );
						}
					}
				}
				output_.variables.reserve( input_.registers.size() );
				output_.variable_names.reserve( input_.registers.size() );
				output_.expressions.reserve( input_.instructions.size() * 3 );
				for ( const auto& variable : input_.registers )
				{
					output_.variables.push_back(
					    width_of( variable.type.bits ) );
					output_.variable_names.push_back( variable.name );
				}
				if ( auto bound = bind_variables(); !bound )
				{
					return std::unexpected( std::move( bound.error() ) );
				}
				if ( auto checked = lift_performance(); !checked )
				{
					return std::unexpected( std::move( checked.error() ) );
				}
				output_.statements.reserve( input_.instructions.size()
				    + input_.labels.size() + input_.parameters.size() );
				for ( std::size_t index = 0; index < input_.parameters.size();
				    ++index )
				{
					const auto& parameter = input_.parameters[ index ];
					if ( parameter.reg )
					{
						const auto base = context_.parameter_base(
						    { static_cast<std::uint32_t>( index ) } );
						for ( std::uint32_t lane = 0;
						    lane < parameter.lanes; ++lane )
						{
							const auto value = context_.append(
							    output_.parameters[ base + lane ].type,
							    ir::parameter_read{ { base + lane } } );
							output_.statements.push_back( { {},
							    ir::assign{
							        { parameter.binding.index + lane },
							        value } } );
						}
					}
				}
				if ( function )
				{
					context_.materialize_formals();
				}
				const auto body = output_.statements.size();
				const auto labels = labels_by_position();
				auto next_label = labels.begin();
				for ( std::size_t index = 0; index <= input_.instructions.size();
				    ++index )
				{
					for ( ; next_label != labels.end()
					    && input_.labels[ *next_label ].instruction_index
					        == index;
					    ++next_label )
					{
						output_.statements.push_back(
						    { {}, ir::label{ { *next_label } } } );
					}
					if ( index == input_.instructions.size() )
					{
						break;
					}
					auto statement
					    = lift_instruction( input_.instructions[ index ] );
					if ( !statement )
					{
						return std::unexpected(
						    std::move( statement.error() ) );
					}
					output_.statements.push_back( std::move( *statement ) );
				}
				if ( auto staged = context_.attach_call_staging(
				         std::span( output_.statements ).subspan( body ) );
				    !staged )
				{
					return std::unexpected( std::move( staged.error() ) );
				}
				context_.collect_local_result();
				return std::move( output_ );
			}

			// ISA 5.1.6.1 and 11.3.1: the 4352-byte limit (32764 since PTX 8.1)
			// includes padding. CUDA C++ structs round up to their alignment.
			check_result lift_parameters()
			{
				const bool function = input_.kind == entry_kind::function;
				output_.parameters.reserve( input_.parameters.size() );
				std::vector<std::uint32_t> bases;
				bases.reserve( input_.parameters.size() );
				std::uint64_t end = 0;
				for ( const auto& parameter : input_.parameters )
				{
					bases.push_back( static_cast<std::uint32_t>(
					    output_.parameters.size() ) );
					const auto bytes = parameter_bytes( parameter );
					if ( function )
					{
						if ( parameter.type.kind == type_class::predicate )
						{
							return lift_context::failure(
							    parameter.span,
							    "unsupported parameter type ."
							        + type_name( parameter.type ) );
						}
						if ( parameter.reg )
						{
							const auto size = parameter.type.bits / 8u;
							output_.parameters.insert(
							    output_.parameters.end(),
							    parameter.lanes,
							    ir::parameter{
							        width_of( parameter.type.bits ),
							        size, size } );
							continue;
						}
						for ( const auto chunk : parameter_chunks( bytes ) )
						{
							const auto size
							    = ir::bit_count( chunk ) / 8u;
							output_.parameters.push_back(
							    { chunk, size, size } );
						}
						continue;
					}
					const auto alignment = parameter.alignment;
					if ( bytes % alignment != 0 )
					{
						return lift_context::failure( parameter.span,
						    "kernel parameter size must be a multiple of "
						    "its alignment" );
					}
					end = ( end + alignment - 1 ) / alignment * alignment
					    + bytes;
					const bool scalar = alignment == bytes
					    && ( bytes == 1 || bytes == 2 || bytes == 4
					        || bytes == 8 );
					const bool floating = scalar && parameter.count == 0
					    && parameter.lanes == 1
					    && parameter.type.kind == type_class::floating_point
					    && ( parameter.type.bits == 32
					        || parameter.type.bits == 64 );
					// .ptr .align applies to the pointee, not the parameter.
					std::optional<ir::address_space> pointer_space;
					if ( parameter.pointer_space )
					{
						pointer_space
						    = lower_space( *parameter.pointer_space );
					}
					output_.parameters.push_back( { scalar
					        ? width_of( static_cast<unsigned>( bytes * 8 ) )
					        : ir::width::b8,
					    static_cast<std::uint32_t>(
					        std::min<std::uint64_t>( bytes,
					            std::numeric_limits<std::uint32_t>::max() ) ),
					    alignment, false, floating, pointer_space,
					    parameter.pointer_alignment } );
				}
				const std::uint64_t limit
				    = version_ < isa_version{ 8, 1 } ? 4352 : 32764;
				if ( end > limit )
				{
					return lift_context::failure( input_.name_span,
					    "kernel parameters exceed " + std::to_string( limit )
					        + " bytes" );
				}
				context_.bind_parameters( std::move( bases ) );
				return {};
			}

		private:
			std::uint32_t parameter_results() const
			{
				return static_cast<std::uint32_t>( std::ranges::count_if(
				    input_.results, []( const parameter_declaration& value )
				    { return !value.reg; } ) );
			}

			check_result require( source_span span, std::string_view directive,
			    isa_version version, unsigned architecture, bool kernel ) const
			{
				if ( kernel != ( input_.kind == entry_kind::kernel ) )
				{
					return lift_context::failure( span,
					    "'" + std::string( directive ) + "' is only allowed on "
					        + ( kernel ? "kernels" : "device functions" ) );
				}
				if ( version_ < version )
				{
					return lift_context::failure( span,
					    "'" + std::string( directive ) + "' requires PTX "
					        + std::to_string( version.major ) + "."
					        + std::to_string( version.minor ) + " or newer" );
				}
				if ( architecture_ < architecture )
				{
					return lift_context::failure( span,
					    "'" + std::string( directive ) + "' requires sm_"
					        + std::to_string( architecture ) + " or newer" );
				}
				return {};
			}

			// Without clusters CUDA C++ can express the .reqntid product, not
			// the exact block shape. ptxas ignores .minnctapersm without a
			// thread limit; .maxnreg and .noreturn only affect code generation.
			check_result lift_performance()
			{
				const bool kernel = input_.kind == entry_kind::kernel;
				if ( input_.frequency )
				{
					if ( auto checked = require( *input_.frequency, "frequency",
					         { 9, 0 }, 10, kernel );
					    !checked )
					{
						return checked;
					}
				}
				if ( input_.used_bytes_mask )
				{
					if ( auto checked = require( *input_.used_bytes_mask,
					         "used_bytes_mask", { 8, 3 }, 50, kernel );
					    !checked )
					{
						return checked;
					}
				}
				if ( input_.mma_throughput )
				{
					if ( auto checked = require( *input_.mma_throughput,
					         "mma_throughput", { 9, 3 }, 10, true );
					    !checked )
					{
						return checked;
					}
					output_.mma_throughput = true;
				}
				if ( input_.enable_smem_spilling )
				{
					if ( auto checked = require( *input_.enable_smem_spilling,
					         "enable_smem_spilling", { 9, 0 }, 75, true );
					    !checked )
					{
						return checked;
					}
					output_.enable_smem_spilling = true;
				}
				const auto& value = input_.performance;
				// ISA 11.9.1: the launch grid counts clusters. CUDA's __block_size__
				// fixes both shapes without a separate __cluster_dims__ attribute.
				if ( value.blocks_are_clusters )
				{
					const auto span = *value.blocks_are_clusters;
					if ( auto checked = require(
					         span, ".blocksareclusters", { 9, 0 }, 90, true );
					    !checked )
					{
						return checked;
					}
					if ( !value.required_threads || !value.cluster_shape )
					{
						return lift_context::failure( span,
						    "'.blocksareclusters' requires '.reqntid' and "
						    "'.reqnctapercluster'" );
					}
					if ( value.max_cluster_rank )
					{
						return lift_context::failure(
						    value.max_cluster_rank->span,
						    "'.blocksareclusters' and '.maxclusterrank' "
						    "cannot both be specified" );
					}
					output_.cluster_block_threads
					    = value.required_threads->value;
				}
				const auto threads
				    = [ & ]( const auto& bound, std::string_view directive,
				          isa_version version ) -> check_result
				{
					if ( !bound )
					{
						return {};
					}
					if ( auto checked
					    = require( bound->span, directive, version, 10, true );
					    !checked )
					{
						return checked;
					}
					std::uint64_t product = 1;
					for ( const auto dimension : bound->value )
					{
						product *= dimension;
						if ( product
						    > std::numeric_limits<std::int32_t>::max() )
						{
							return lift_context::failure( bound->span,
							    "directive value is out of range" );
						}
					}
					output_.max_threads = static_cast<std::uint32_t>( product );
					return {};
				};
				if ( value.max_threads && value.required_threads )
				{
					return lift_context::failure( value.required_threads->span,
					    "'.maxntid' and '.reqntid' cannot both be specified" );
				}
				if ( auto checked
				    = threads( value.max_threads, ".maxntid", { 1, 3 } );
				    !checked )
				{
					return checked;
				}
				if ( auto checked
				    = threads( value.required_threads, ".reqntid", { 2, 1 } );
				    !checked )
				{
					return checked;
				}
				if ( value.min_blocks )
				{
					if ( auto checked = require( value.min_blocks->span,
					         ".minnctapersm", { 2, 0 }, 20, true );
					    !checked )
					{
						return checked;
					}
					if ( value.min_blocks->value
					    > std::numeric_limits<std::int32_t>::max() )
					{
						return lift_context::failure(
						    value.min_blocks->span,
						    "directive value is out of range" );
					}
					if ( output_.max_threads )
					{
						output_.min_blocks = value.min_blocks->value;
					}
				}
				if ( value.max_registers )
				{
					if ( auto checked = require( value.max_registers->span,
					         ".maxnreg", { 1, 3 }, 10, true );
					    !checked )
					{
						return checked;
					}
					if ( value.max_registers->value
					    > std::numeric_limits<std::int32_t>::max() )
					{
						return lift_context::failure(
						    value.max_registers->span,
						    "directive value is out of range" );
					}
					output_.max_registers = value.max_registers->value;
				}
				// __cluster_dims__ encodes .explicitcluster and .reqnctapercluster.
				// As the third __launch_bounds__ argument, .maxclusterrank needs a thread limit.
				if ( value.explicit_cluster )
				{
					if ( auto checked = require( *value.explicit_cluster,
					         ".explicitcluster", { 7, 8 }, 90, true );
					    !checked )
					{
						return checked;
					}
					output_.explicit_cluster = true;
				}
				if ( value.cluster_shape )
				{
					if ( auto checked = require( value.cluster_shape->span,
					         ".reqnctapercluster", { 7, 8 }, 90, true );
					    !checked )
					{
						return checked;
					}
					if ( !value.explicit_cluster && !value.blocks_are_clusters )
					{
						return lift_context::failure(
						    value.cluster_shape->span,
						    "'.reqnctapercluster' without "
						    "'.explicitcluster' is unsupported" );
					}
					output_.cluster_shape = value.cluster_shape->value;
				}
				if ( value.max_cluster_rank )
				{
					if ( auto checked = require( value.max_cluster_rank->span,
					         ".maxclusterrank", { 7, 8 }, 90, true );
					    !checked )
					{
						return checked;
					}
					if ( !output_.max_threads )
					{
						return lift_context::failure(
						    value.max_cluster_rank->span,
						    "'.maxclusterrank' without a thread limit is "
						    "unsupported" );
					}
					if ( value.max_cluster_rank->value
					    > std::numeric_limits<std::int32_t>::max() )
					{
						return lift_context::failure(
						    value.max_cluster_rank->span,
						    "directive value is out of range" );
					}
					output_.max_cluster_rank = value.max_cluster_rank->value;
				}
				if ( value.noreturn )
				{
					return require(
					    *value.noreturn, ".noreturn", { 6, 4 }, 30, false );
				}
				return {};
			}

			check_result bind_variables()
			{
				std::vector<std::uint32_t> bindings( input_.module_variables );
				std::iota( bindings.begin(), bindings.end(), 0u );
				const auto module_count
				    = static_cast<std::uint32_t>( program_.variables.size() );
				for ( const auto& variable : input_.variables )
				{
					if ( auto checked = check_variable_attributes(
					         variable, version_, architecture_ );
					    !checked )
					{
						return checked;
					}
					if ( variable.space == memory_space::param )
					{
						bindings.push_back( static_cast<std::uint32_t>(
						    output_.variables.size() ) );
						for ( const auto chunk :
						    parameter_chunks( variable_bytes( variable ) ) )
						{
							output_.variables.push_back( chunk );
						}
						continue;
					}
					auto lowered = to_initialized_variable( program_, variable,
					    version_, functions_, kernels_, &input_, bindings );
					if ( !lowered )
					{
						return std::unexpected(
						    std::move( lowered.error() ) );
					}
					bindings.push_back( module_count
					    + static_cast<std::uint32_t>(
					        output_.memory_variables.size() ) );
					output_.memory_variables.push_back( std::move( *lowered ) );
				}
				std::uint32_t parameter_result = 0;
				for ( const auto& result : input_.results )
				{
					if ( result.reg )
					{
						for ( std::uint32_t lane = 0; lane < result.lanes;
						    ++lane )
						{
							output_.results.push_back(
							    { result.binding.index + lane } );
						}
						continue;
					}
					const auto first = bindings[ input_.module_variables
					    + parameter_result ];
					const auto chunks = parameter_chunks( variable_bytes(
					    input_.variables[ parameter_result ] ) );
					for ( std::uint32_t chunk = 0; chunk < chunks.size();
					    ++chunk )
					{
						output_.results.push_back( { first + chunk } );
					}
					++parameter_result;
				}
				context_.bind_symbols( std::move( bindings ) );
				return {};
			}

			// ISA 9.7.10.8/9.7.10.11: call argument and result accesses cannot be
			// predicated; 5.1.6.4: return parameters cannot be read in the callee.
			check_result check_parameter_access( const instruction& input ) const
			{
				const address_operand* address = nullptr;
				bool store = false;
				if ( const auto* value = std::get_if<load>( &input.operation ) )
				{
					address = value->space == memory_space::param
					    ? &value->address
					    : nullptr;
				}
				else if ( const auto* value
				    = std::get_if<vector_load>( &input.operation ) )
				{
					address = value->space == memory_space::param
					    ? &value->address
					    : nullptr;
				}
				else if ( const auto* value
				    = std::get_if<ptx::store>( &input.operation ) )
				{
					address = value->space == memory_space::param
					    ? &value->address
					    : nullptr;
					store = true;
				}
				else if ( const auto* value
				    = std::get_if<vector_store>( &input.operation ) )
				{
					address = value->space == memory_space::param
					    ? &value->address
					    : nullptr;
					store = true;
				}
				const auto* symbol
				    = address ? std::get_if<symbol_id>( &address->base ) : nullptr;
				if ( !symbol || symbol->index < input_.module_variables
				    || symbol->index
				        >= input_.module_variables + input_.variables.size() )
				{
					return {};
				}
				const bool returned
				    = symbol->index - input_.module_variables < parameter_results();
				if ( returned && !store )
				{
					return lift_context::failure( address->base_span,
					    "return parameters cannot be read" );
				}
				if ( !returned && input.guard )
				{
					return lift_context::failure( input.opcode_span,
					    "call argument and result parameters cannot be "
					    "accessed by "
					    "predicated instructions" );
				}
				return {};
			}

			std::vector<std::uint32_t> labels_by_position() const
			{
				std::vector<std::uint32_t> labels( input_.labels.size() );
				std::iota( labels.begin(), labels.end(), 0u );
				std::ranges::stable_sort( labels, {},
				    [ this ]( std::uint32_t label )
				    { return input_.labels[ label ].instruction_index; } );
				return labels;
			}

			std::expected<ir::statement, diagnostic> lift_instruction(
			    const instruction& input )
			{
				std::optional<ir::predicate_guard> guard;
				if ( input.guard )
				{
					if ( const auto checked = context_.check_register(
					         input.guard->predicate, operand_role::predicate,
					         { type_class::predicate, 1 } );
					    !checked )
					{
						return std::unexpected( checked.error() );
					}
					guard = ir::predicate_guard{
					    { input.guard->predicate.id.index },
					    input.guard->negated };
				}
				if ( input_.kind == entry_kind::function
				    && std::holds_alternative<exit_thread>( input.operation ) )
				{
					return std::unexpected( diagnostic{ input.opcode_span,
					    "exit inside device functions is unsupported" } );
				}
				// Independent mode requires a sampler for tex/tld4. txq and
				// istypep assemble but their behavior here is unverified.
				if ( ( std::holds_alternative<texture_fetch>( input.operation )
				         || std::holds_alternative<texture_query>( input.operation )
				         || std::holds_alternative<opaque_type_test>(
				             input.operation ) )
				    && std::ranges::any_of( program_.header.target_options,
				        []( const target_option& option )
				        { return option.name == "texmode_independent"; } ) )
				{
					return std::unexpected( diagnostic{ input.opcode_span,
					    "texture instructions in 'texmode_independent' modules "
					    "are "
					    "unsupported" } );
				}
				if ( auto checked = check_parameter_access( input ); !checked )
				{
					return std::unexpected( std::move( checked.error() ) );
				}
				context_.allow_symbol_values(
				    std::holds_alternative<move_value>( input.operation ) );
				const auto view = describe_instruction( input.operation );
				const auto& rule = *view.rule;
				for ( unsigned index = 0; index < view.type_count; ++index )
				{
					if ( !rule.types.contains( view.types[ index ] ) )
					{
						return std::unexpected(
						    diagnostic{ input.opcode_span,
						        "'" + mnemonic_name( view )
						            + "' does not support type ."
						            + type_name( view.types[ index ] ) } );
					}
				}
				if ( version_ < rule.version )
				{
					return std::unexpected( diagnostic{ input.opcode_span,
					    "'" + mnemonic_name( view ) + "' requires PTX "
					        + std::to_string( rule.version.major ) + "."
					        + std::to_string( rule.version.minor )
					        + " or newer" } );
				}
				if ( architecture_ < rule.architecture )
				{
					// Only a real parameter-window conversion needs sm_70.
					const auto* conversion
					    = std::get_if<convert_address>( &input.operation );
					if ( !context_.parameter_copies() || architecture_ < 20
					    || !conversion
					    || conversion->space != memory_space::param )
					{
						return std::unexpected( diagnostic{
						    input.opcode_span,
						    "'" + mnemonic_name( view ) + "' requires sm_"
						        + std::to_string( rule.architecture )
						        + " or newer" } );
					}
				}
				if ( !provides_target_features(
				         program_.header.target, rule.targets ) )
				{
					return std::unexpected( diagnostic{ input.opcode_span,
					    "'" + mnemonic_name( view ) + "' requires target "
					        + target_list( rule.targets ) } );
				}
				for ( std::size_t index = 0; index < rule.roles.size(); ++index )
				{
					const auto role = rule.roles[ index ];
					auto expected = view.types[ 0 ];
					switch ( role )
					{
					case operand_role::wide:
						expected.bits = static_cast<std::uint8_t>(
						    expected.bits * 2 );
						break;
					case operand_role::predicate:
						expected = { type_class::predicate, 1 };
						break;
					case operand_role::shift_amount:
						expected = { type_class::unsigned_integer, 32 };
						break;
					case operand_role::address:
						expected = { type_class::unsigned_integer, 64 };
						break;
					case operand_role::conversion_source:
						expected = view.types[ 1 ];
						break;
					default:
						break;
					}
					const auto checked = std::visit(
					    [ & ]( const auto* operand )
					    {
						    return context_.check_operand(
						        *operand, role, expected );
					    },
					    view.operands[ index ] );
					if ( !checked )
					{
						return std::unexpected( checked.error() );
					}
				}
				auto lowered = std::visit( [ this ]( const auto& value )
				    { return lower( context_, value ); }, input.operation );
				if ( !lowered )
				{
					return std::unexpected( std::move( lowered.error() ) );
				}
				return ir::statement{ guard, std::move( *lowered ) };
			}

			const module& program_;
			const entry& input_;
			isa_version version_;
			unsigned architecture_;
			std::span<const std::optional<std::uint32_t>> functions_;
			std::span<const std::optional<std::uint32_t>> kernels_;
			ir::kernel output_;
			lift_context context_;
		};
	}

	namespace
	{
		// ISA 11.7.3 and 11.7.4: `.weak` needs PTX 3.1; `.common` PTX 5.0 and sm_20.
		// Within one module both behave like `.visible`.
		check_result check_linkage( linkage_kind kind, source_span span,
		    isa_version version, unsigned architecture )
		{
			if ( kind == linkage_kind::weak && version < isa_version{ 3, 1 } )
			{
				return lift_context::failure(
				    span, "'.weak' requires PTX 3.1 or newer" );
			}
			if ( kind == linkage_kind::common )
			{
				if ( version < isa_version{ 5, 0 } )
				{
					return lift_context::failure(
					    span, "'.common' requires PTX 5.0 or newer" );
				}
				if ( architecture < 20 )
				{
					return lift_context::failure(
					    span, "'.common' requires sm_20 or newer" );
				}
			}
			return {};
		}

		// NVCC's extern "C" device ABI promotes 8- and 16-bit scalars to .b32
		// and passes byte arrays as naturally padded, aligned structs.
		std::expected<ir::kernel, diagnostic> lift_external( const entry& input )
		{
			ir::kernel output;
			output.name = input.name;
			output.name_span = input.name_span;
			output.external = true;
			const bool arrays = has_arrays( input );
			output.parameters.reserve( input.parameters.size() );
			for ( const auto& parameter : input.parameters )
			{
				if ( const auto* error
				    = native_parameter_error( parameter, arrays ) )
				{
					return lift_context::failure( parameter.span, error );
				}
				if ( !parameter.flattened )
				{
					const auto size = parameter.type.bits / 8u;
					output.parameters.push_back(
					    { width_of( parameter.type.bits ), size, size } );
					continue;
				}
				for ( const auto chunk :
				    parameter_chunks( parameter_bytes( parameter ) ) )
				{
					const auto size = ir::bit_count( chunk ) / 8u;
					output.parameters.push_back( { chunk, size, size } );
				}
			}
			if ( input.results.size() > 1 )
			{
				return lift_context::failure( input.results[ 1 ].span,
				    "external functions return at most one value" );
			}
			for ( const auto& result : input.results )
			{
				if ( const auto* error = native_parameter_error( result, arrays ) )
				{
					return lift_context::failure( result.span, error );
				}
				output.variables = parameter_chunks( parameter_bytes( result ) );
				output.results.reserve( output.variables.size() );
				for ( std::uint32_t i = 0; i < output.variables.size(); ++i )
				{
					output.results.push_back( { i } );
				}
			}
			if ( arrays )
			{
				output.external_abi = array_layout( input );
			}
			return output;
		}
	}

	std::expected<ir::module, diagnostic> lift( const module& input )
	{
		const auto target = check_header( input.header );
		if ( !target )
		{
			return std::unexpected( target.error() );
		}
		const isa_version version{ input.header.version_major, input.header.version_minor };
		const auto architecture = ( *target )->architecture;
		if ( input.language && version < isa_version{ 9, 3 } )
		{
			return std::unexpected(
			    diagnostic{ *input.language, ".language requires PTX 9.3 or newer" } );
		}
		if ( version < isa_version{ 9, 4 } )
		{
			if ( input.loc_intermediate )
			{
				return std::unexpected( diagnostic{ *input.loc_intermediate,
				    ".loc_intermediate requires PTX 9.4 or newer" } );
			}
			if ( input.intermediate_source_section )
			{
				return std::unexpected( diagnostic{
				    *input.intermediate_source_section,
				    ".nv_intermediate_source_section requires PTX 9.4 or newer" } );
			}
		}
		if ( version < isa_version{ 8, 3 } )
		{
			if ( auto checked = check_storage_version( input ); !checked )
			{
				return std::unexpected( std::move( checked.error() ) );
			}
		}
		for ( const auto& variable : input.variables )
		{
			if ( auto checked
			    = check_variable_attributes( variable, version, architecture );
			    !checked )
			{
				return std::unexpected( std::move( checked.error() ) );
			}
			if ( auto checked = check_linkage(
			         variable.linkage, variable.linkage_span, version, architecture );
			    !checked )
			{
				return std::unexpected( std::move( checked.error() ) );
			}
		}
		bool spilling_checked = false;
		for ( const auto& entry : input.entries )
		{
			// ISA 11.3.2 applies even to a declaration without a body.
			if ( variadic( entry ) )
			{
				const auto& tail = entry.parameters.back();
				if ( version < isa_version{ 6, 0 } )
				{
					return lift_context::failure( tail.span,
					    "unsized parameters require PTX 6.0 or newer" );
				}
				if ( architecture < 30 )
				{
					return lift_context::failure( tail.span,
					    "unsized parameters require sm_30 or newer" );
				}
				// The local copy must fit even with the last chunk padded.
				if ( tail.count > std::numeric_limits<std::uint32_t>::max() - 7u )
				{
					return lift_context::failure(
					    tail.span, "unsized parameter extent is too large" );
				}
			}
			if ( entry.enable_smem_spilling && !spilling_checked )
			{
				if ( auto checked
				    = check_spilling( input, *entry.enable_smem_spilling );
				    !checked )
				{
					return std::unexpected( std::move( checked.error() ) );
				}
				spilling_checked = true;
			}
			if ( auto checked = check_linkage(
			         entry.linkage, entry.linkage_span, version, architecture );
			    !checked )
			{
				return std::unexpected( std::move( checked.error() ) );
			}
		}
		std::vector<std::optional<std::uint32_t>> functions( input.entries.size() );
		std::vector<std::optional<std::uint32_t>> kernels( input.entries.size() );
		std::uint32_t callable = 0;
		std::uint32_t launchable = 0;
		for ( std::size_t index = 0; index < input.entries.size(); ++index )
		{
			const auto& entry = input.entries[ index ];
			if ( entry.kind == entry_kind::function
			    && ( entry.defined || entry.linkage == linkage_kind::external ) )
			{
				functions[ index ] = callable++;
			}
			else if ( entry.kind == entry_kind::kernel && entry.defined )
			{
				kernels[ index ] = launchable++;
			}
		}
		ir::module output;
		output.memory_variables.reserve( input.variables.size() );
		for ( const auto& variable : input.variables )
		{
			auto lowered = to_initialized_variable(
			    input, variable, version, functions, kernels );
			if ( !lowered )
			{
				return std::unexpected( std::move( lowered.error() ) );
			}
			output.memory_variables.push_back( std::move( *lowered ) );
		}
		output.functions.reserve( callable );
		output.kernels.reserve( input.entries.size() - callable );
		for ( const auto& entry : input.entries )
		{
			if ( !entry.defined )
			{
				if ( entry.kind == entry_kind::function
				    && entry.linkage == linkage_kind::external )
				{
					if ( architecture < 20 )
					{
						return std::unexpected( diagnostic{ entry.name_span,
						    "device functions require sm_20 or newer" } );
					}
					auto declared = lift_external( entry );
					if ( !declared )
					{
						return std::unexpected(
						    std::move( declared.error() ) );
					}
					output.functions.push_back( std::move( *declared ) );
				}
				continue;
			}
			entry_lifter lifter(
			    input, entry, version, architecture, functions, kernels );
			auto kernel = lifter.run();
			if ( !kernel )
			{
				return std::unexpected( kernel.error() );
			}
			( entry.kind == entry_kind::function ? output.functions : output.kernels )
			    .push_back( std::move( *kernel ) );
		}
		return output;
	}
}
