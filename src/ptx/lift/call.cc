#include "families.hh"

#include <algorithm>
#include <bit>
#include <expected>
#include <iterator>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace kerneldec::ptx
{
	namespace
	{
		// Direct calls exist since PTX 1.0 and indirect calls (through a prototype or a
		// call target list) since PTX 2.1; `.param` arguments and results need sm_20.
		constexpr instruction_rule rules[]{
		    { "call", {}, {}, { 1, 0 }, 20 },
		    { "call.uni", {}, {}, { 1, 0 }, 20 },
		    { "call", {}, {}, { 2, 1 }, 20 },
		    { "call.uni", {}, {}, { 2, 1 }, 20 },
		};

		std::string size_mismatch( unsigned bits )
		{
			return "expected a " + std::to_string( bits ) + "-bit argument";
		}

		std::string count_message( std::size_t count, std::string_view noun )
		{
			return "expected " + std::to_string( count ) + " " + std::string( noun )
			    + ( count == 1 ? "" : "s" );
		}

		// Chunk calls also accept scalar bindings for power-of-two arrays up to
		// eight bytes. Native array calls require their exact .param layout.
		bool aggregate( const parameter_declaration& value, bool external = false )
		{
			return ( value.flattened && ( external || value.count != 0 ) )
			    || ( !value.reg && value.type.bits == 128 );
		}

		std::string aggregate_mismatch( const parameter_declaration& value )
		{
			return "expected a " + std::to_string( parameter_bytes( value ) )
			    + "-byte .param variable";
		}

		std::expected<ir::variable_id, diagnostic> aggregate_variable(
		    const lift_context& context, const operand& value,
		    const parameter_declaration& parameter, bool external )
		{
			const auto* symbol = std::get_if<symbol_id>( &value.value );
			const auto variable
			    = symbol ? context.parameter_variable( *symbol ) : std::nullopt;
			if ( !variable
			    || context.symbol_bytes( *symbol ) != parameter_bytes( parameter ) )
			{
				return lift_context::failure(
				    value.span, aggregate_mismatch( parameter ) );
			}
			if ( external )
			{
				const auto& actual = context.symbol_declaration( *symbol );
				if ( !actual.array || actual.alignment != parameter.alignment )
				{
					return lift_context::failure( value.span,
					    "expected a .param array with matching alignment" );
				}
			}
			return *variable;
		}

		check_result scalar_slot( const lift_context& context, symbol_id symbol,
		    source_span span, const parameter_declaration& parameter )
		{
			const auto& actual = context.symbol_declaration( symbol );
			if ( actual.array )
			{
				return lift_context::failure(
				    span, "expected a scalar .param variable" );
			}
			if ( actual.alignment != parameter.alignment )
			{
				return lift_context::failure( span,
				    "expected a scalar .param variable with matching alignment" );
			}
			return {};
		}

		// ISA 11.3.2: the last byte array may be shorter than the module-wide
		// bound, or absent. Never read the following caller slot as padding.
		check_result variadic_argument( lift_context& context, const call_operand* value,
		    const parameter_declaration& formal, std::vector<ir::expression_id>& arguments )
		{
			ir::variable_id first{};
			std::uint64_t bytes = 0;
			if ( value )
			{
				const auto* id = std::get_if<symbol_id>( &value->value );
				const auto& scope = context.scope();
				const bool has_result
				    = !scope.results.empty() && !scope.results.front().reg;
				if ( !id || id->index < scope.module_variables + has_result )
				{
					return lift_context::failure(
					    value->span, "expected a local .param byte array" );
				}
				const auto& actual = context.symbol_declaration( *id );
				const auto slot = context.parameter_variable( *id );
				if ( !slot || !actual.array || actual.unsized || actual.vector
				    || actual.type.kind != type_class::bit || actual.type.bits != 8
				    || actual.count > formal.count
				    || actual.alignment != formal.alignment )
				{
					return lift_context::failure( value->span,
					    "expected a sized .param .b8 array with matching "
					    "alignment" );
				}
				first = *slot;
				bytes = actual.count;
			}

			for ( auto remaining = formal.count; remaining; )
			{
				const auto chunk = std::min<std::uint64_t>( remaining, 8 );
				const auto bits
				    = static_cast<unsigned>( std::bit_ceil( chunk ) * 8 );
				remaining -= chunk;
				if ( !bytes )
				{
					arguments.push_back( context.constant( bits, 0 ) );
					continue;
				}
				auto input = context.read_variable( first );
				++first.index;
				const auto used = std::min<std::uint64_t>( bytes, 8 );
				bytes -= used;
				// A 3-, 5-, 6- or 7-byte tail already has padding in its IR slot.
				if ( !std::has_single_bit( used ) )
				{
					const auto width = context.expression_width( input );
					const auto mask = context.constant( ir::bit_count( width ),
					    ( std::uint64_t{ 1 } << ( used * 8 ) ) - 1 );
					input = context.append(
					    width, ir::bitwise_and{ input, mask } );
				}
				arguments.push_back( context.resize( input, bits ) );
			}
			return {};
		}

		// Arguments are passed by value: a register or `.param` variable of exactly the
		// parameter's size, or a literal converted to the parameter type.
		check_result argument( lift_context& context, const operand& value,
		    const parameter_declaration& declared, bool external,
		    std::vector<ir::expression_id>& arguments )
		{
			if ( aggregate( declared, external ) )
			{
				const auto variable
				    = aggregate_variable( context, value, declared, external );
				if ( !variable )
				{
					return std::unexpected( variable.error() );
				}
				const auto chunks = ( parameter_bytes( declared ) + 7 ) / 8;
				for ( std::uint32_t chunk = 0; chunk < chunks; ++chunk )
				{
					arguments.push_back(
					    context.read_variable( { variable->index + chunk } ) );
				}
				return {};
			}
			const auto parameter = declared.type;
			if ( const auto* reg = std::get_if<register_id>( &value.value ) )
			{
				for ( unsigned lane = 0; lane < declared.lanes; ++lane )
				{
					arguments.push_back(
					    context.read_register( { reg->index + lane } ) );
				}
				return {};
			}
			if ( const auto* symbol = std::get_if<symbol_id>( &value.value ) )
			{
				const auto variable = context.parameter_variable( *symbol );
				if ( !variable )
				{
					return lift_context::failure( value.span,
					    "expected a register, literal, or .param variable "
					    "argument" );
				}
				if ( context.symbol_bytes( *symbol ) * 8 != parameter.bits )
				{
					return lift_context::failure(
					    value.span, size_mismatch( parameter.bits ) );
				}
				if ( external )
				{
					if ( auto checked
					    = scalar_slot( context, *symbol, value.span, declared );
					    !checked )
					{
						return checked;
					}
				}
				arguments.push_back( context.read_variable( *variable ) );
				return {};
			}
			if ( std::holds_alternative<function_id>( value.value )
			    || ( context.scope().kind == entry_kind::function
			        && std::holds_alternative<parameter_id>( value.value ) ) )
			{
				return lift_context::failure( value.span,
				    "expected a register, literal, or .param variable argument" );
			}
			auto read = context.read_operand( value, parameter );
			if ( !read )
			{
				return std::unexpected( std::move( read.error() ) );
			}
			arguments.push_back( *read );
			return {};
		}

		check_result result( const lift_context& context, const operand& value,
		    const parameter_declaration& declared, bool external,
		    std::vector<ir::variable_id>& results )
		{
			if ( aggregate( declared, external ) )
			{
				const auto variable
				    = aggregate_variable( context, value, declared, external );
				if ( !variable )
				{
					return std::unexpected( variable.error() );
				}
				const auto chunks = ( parameter_bytes( declared ) + 7 ) / 8;
				for ( std::uint32_t chunk = 0; chunk < chunks; ++chunk )
				{
					results.push_back( { variable->index + chunk } );
				}
				return {};
			}
			const unsigned bits = declared.type.bits;
			if ( const auto* reg = std::get_if<register_id>( &value.value ) )
			{
				for ( unsigned lane = 0; lane < declared.lanes; ++lane )
				{
					results.push_back( { reg->index + lane } );
				}
				return {};
			}
			const auto* symbol = std::get_if<symbol_id>( &value.value );
			const auto variable
			    = symbol ? context.parameter_variable( *symbol ) : std::nullopt;
			if ( !variable )
			{
				return lift_context::failure(
				    value.span, "expected a register or .param variable result" );
			}
			if ( context.symbol_bytes( *symbol ) * 8 != bits )
			{
				return lift_context::failure( value.span,
				    "expected a " + std::to_string( bits ) + "-bit result" );
			}
			if ( external )
			{
				if ( auto checked
				    = scalar_slot( context, *symbol, value.span, declared );
				    !checked )
				{
					return checked;
				}
			}
			results.push_back( *variable );
			return {};
		}

		check_result check_symbol( const lift_context& context, const call_operand& value,
		    const parameter_declaration& formal, bool result )
		{
			const auto* reg = std::get_if<register_id>( &value.value );
			if ( value.lanes != formal.lanes || ( formal.lanes > 1 && !reg ) )
			{
				return lift_context::failure( value.span,
				    "call operand must match the formal register lane count" );
			}
			const auto* symbol = std::get_if<symbol_id>( &value.value );
			const auto& scope = context.scope();
			if ( symbol
			    && symbol->index >= scope.module_variables + scope.variables.size() )
			{
				return lift_context::failure(
				    value.span, "symbol ID is out of range" );
			}
			if ( const auto* id = std::get_if<parameter_id>( &value.value );
			    id && id->index >= scope.parameters.size() )
			{
				return lift_context::failure(
				    value.span, "parameter ID is out of range" );
			}
			if ( reg )
			{
				if ( reg->index >= scope.registers.size()
				    || value.lanes > scope.registers.size() - reg->index )
				{
					return lift_context::failure(
					    value.span, "register ID is out of range" );
				}
				// A register of the same width cannot substitute for an aggregate .param slot.
				if ( aggregate( formal ) )
				{
					return {};
				}
				for ( unsigned lane = 0; lane < value.lanes; ++lane )
				{
					const auto type
					    = context.register_type( { reg->index + lane } );
					if ( type.kind == type_class::predicate
					    || type.bits != formal.type.bits || type.bits == 128 )
					{
						return lift_context::failure( value.span,
						    result ? "expected a "
						            + std::to_string( formal.type.bits )
						            + "-bit result"
						           : size_mismatch( formal.type.bits ) );
					}
				}
			}
			return {};
		}

		struct signature
		{
			std::span<const parameter_declaration> results;
			std::span<const parameter_declaration> parameters;
			std::optional<std::uint32_t> abi_function{};

			bool variadic() const
			{
				return !parameters.empty() && parameters.back().variadic;
			}

			bool has_arrays() const
			{
				return std::ranges::any_of(
				           results, &parameter_declaration::flattened )
				    || std::ranges::any_of(
				        parameters, &parameter_declaration::flattened );
			}
		};

		check_result lower_values( lift_context& context, const call& operation,
		    signature callee, std::vector<ir::expression_id>& arguments,
		    std::vector<ir::variable_id>& results, source_span span )
		{
			const bool variadic = callee.variadic();
			const auto fixed = callee.parameters.size() - variadic;
			if ( operation.arguments.size() < fixed
			    || operation.arguments.size() > callee.parameters.size() )
			{
				if ( variadic )
				{
					return lift_context::failure( span,
					    count_message( fixed, "argument" )
					        + " and an optional .param byte array" );
				}
				return lift_context::failure(
				    span, count_message( fixed, "argument" ) );
			}
			arguments.reserve( operation.arguments.size() );
			for ( std::size_t index = 0; index < fixed; ++index )
			{
				const auto& value = operation.arguments[ index ];
				if ( auto checked = check_symbol(
				         context, value, callee.parameters[ index ], false );
				    !checked )
				{
					return checked;
				}
				if ( auto checked
				    = argument( context, value, callee.parameters[ index ],
				        callee.abi_function.has_value(), arguments );
				    !checked )
				{
					return checked;
				}
			}
			if ( variadic )
			{
				const auto& formal = callee.parameters.back();
				const auto* value = operation.arguments.size() == fixed
				    ? nullptr
				    : &operation.arguments.back();
				if ( value )
				{
					if ( auto checked
					    = check_symbol( context, *value, formal, false );
					    !checked )
					{
						return checked;
					}
				}
				if ( auto checked
				    = variadic_argument( context, value, formal, arguments );
				    !checked )
				{
					return checked;
				}
			}
			if ( operation.results.empty() )
			{
				return {};
			}
			if ( callee.results.empty() )
			{
				return lift_context::failure( operation.results.front().span,
				    "function has no return value" );
			}
			if ( operation.results.size() != callee.results.size() )
			{
				return lift_context::failure( operation.results.front().span,
				    count_message( callee.results.size(), "result" ) );
			}
			for ( std::size_t index = 0; index < operation.results.size(); ++index )
			{
				const auto& value = operation.results[ index ];
				if ( auto checked
				    = check_symbol( context, value, callee.results[ index ], true );
				    !checked )
				{
					return checked;
				}
				if ( auto checked = result( context, value, callee.results[ index ],
				         callee.abi_function.has_value(), results );
				    !checked )
				{
					return checked;
				}
			}
			return {};
		}

		std::vector<ir::width> widths( std::span<const parameter_declaration> values )
		{
			std::vector<ir::width> result;
			result.reserve( values.size() );
			for ( const auto& value : values )
			{
				if ( aggregate( value ) )
				{
					std::ranges::copy(
					    parameter_chunks( parameter_bytes( value ) ),
					    std::back_inserter( result ) );
					continue;
				}
				result.insert(
				    result.end(), value.lanes, width_of( value.type.bits ) );
			}
			return result;
		}

		bool same_signature( signature left, const entry& right, bool arrays )
		{
			const auto same = [ arrays ]( std::span<const parameter_declaration> a,
			                      std::span<const parameter_declaration> b )
			{
				return std::ranges::equal( a, b,
				    [ arrays ]( const parameter_declaration& x,
				        const parameter_declaration& y )
				    {
					    return x.type.bits == y.type.bits && x.lanes == y.lanes
					        && x.variadic == y.variadic
					        && aggregate( x ) == aggregate( y )
					        && x.flattened == y.flattened
					        && ( !arrays
					            || ( x.reg == y.reg
					                && x.alignment == y.alignment ) )
					        && parameter_bytes( x ) == parameter_bytes( y );
				    } );
			};
			return same( left.results, right.results )
			    && same( left.parameters, right.parameters );
		}

		std::expected<const entry*, diagnostic> defined_function(
		    const lift_context& context, function_id id, source_span span )
		{
			const auto& entries = context.program().entries;
			if ( id.index >= entries.size() )
			{
				return lift_context::failure( span, "function ID is out of range" );
			}
			const auto& callee = entries[ id.index ];
			if ( callee.kind != entry_kind::function || !context.function_index( id ) )
			{
				return lift_context::failure( span,
				    "function '" + callee.name
				        + "' has no definition in this module" );
			}
			return &callee;
		}

		// The prototype of an indirect call: a `.callprototype`, or the shared signature
		// of every function in a `.calltargets` list.
		std::expected<signature, diagnostic> indirect_signature(
		    const lift_context& context, const call_signature& reference )
		{
			const auto& scope = context.scope();
			if ( reference.kind == call_signature_kind::prototype )
			{
				if ( reference.index >= scope.prototypes.size() )
				{
					return lift_context::failure(
					    reference.span, "prototype ID is out of range" );
				}
				const auto& prototype = scope.prototypes[ reference.index ];
				for ( const auto* list :
				    { &prototype.results, &prototype.parameters } )
				{
					for ( const auto& value : *list )
					{
						if ( value.variadic
						    || ( value.reg && value.type.bits == 128 ) )
						{
							return lift_context::failure( value.span,
							    "unsupported indirect call parameter" );
						}
						if ( value.type.kind == type_class::predicate )
						{
							return lift_context::failure( value.span,
							    "predicate parameters are "
							    "unsupported" );
						}
					}
				}
				if ( prototype.results.size() > 1
				    && std::ranges::any_of( prototype.results,
				        []( const parameter_declaration& value )
				        { return !value.reg; } ) )
				{
					return lift_context::failure(
					    prototype.results.front().span,
					    "multiple return parameters require the .reg state "
					    "space" );
				}
				signature declared{ prototype.results, prototype.parameters };
				if ( !declared.has_arrays() )
				{
					return declared;
				}
				// An exact signature determines the layout, independently of
				// linkage. The representative is not the runtime call target.
				const auto& entries = context.program().entries;
				for ( std::uint32_t i = 0; i < entries.size(); ++i )
				{
					const auto& function = entries[ i ];
					const auto index = context.function_index( { i } );
					if ( !index || !same_signature( declared, function, true ) )
					{
						continue;
					}
					if ( native_array_abi( function ) )
					{
						declared.abi_function = index;
					}
					return declared;
				}
				return lift_context::failure( reference.span,
				    "array call prototype requires a matching function "
				    "declaration or definition" );
			}
			if ( reference.index >= scope.call_targets.size() )
			{
				return lift_context::failure(
				    reference.span, "call target list ID is out of range" );
			}
			const auto& targets = scope.call_targets[ reference.index ];
			const entry* first = nullptr;
			for ( std::size_t index = 0; index < targets.functions.size(); ++index )
			{
				const auto callee = defined_function( context,
				    targets.functions[ index ], targets.function_spans[ index ] );
				if ( !callee )
				{
					return std::unexpected( callee.error() );
				}
				const signature current{
				    ( *callee )->results, ( *callee )->parameters };
				if ( current.variadic() )
				{
					return lift_context::failure(
					    targets.function_spans[ index ],
					    "an unsized parameter requires a direct call" );
				}
				if ( !first )
				{
					first = *callee;
					continue;
				}
				if ( !same_signature( current, *first, current.has_arrays() ) )
				{
					return lift_context::failure(
					    targets.function_spans[ index ],
					    "call targets must share one signature" );
				}
			}
			signature shared{ first->results, first->parameters };
			if ( native_array_abi( *first ) )
			{
				shared.abi_function
				    = context.function_index( targets.functions.front() );
			}
			return shared;
		}
	}

	std::span<const instruction_rule> call_rules()
	{
		return rules;
	}

	instruction_view describe( const call& value )
	{
		const bool indirect = std::holds_alternative<register_id>( value.callee.value );
		return { &rules[ ( indirect ? 2 : 0 ) + ( value.uniform ? 1 : 0 ) ], {}, 0, {} };
	}

	lower_result lower( lift_context& context, const call& operation )
	{
		if ( const auto* function = std::get_if<function_id>( &operation.callee.value ) )
		{
			if ( operation.signature )
			{
				return lift_context::failure( operation.signature->span,
				    "direct calls cannot name a prototype or call targets" );
			}
			const auto callee
			    = defined_function( context, *function, operation.callee.span );
			if ( !callee )
			{
				return std::unexpected( callee.error() );
			}
			ir::call lowered{ *context.function_index( *function ), {}, {} };
			signature declared{ ( *callee )->results, ( *callee )->parameters };
			if ( !( *callee )->defined && declared.has_arrays() )
			{
				if ( declared.variadic() )
				{
					return lift_context::failure( operation.callee.span,
					    "an unsized parameter requires a local definition" );
				}
				declared.abi_function = lowered.function;
			}
			if ( auto lowered_values = lower_values( context, operation, declared,
			         lowered.arguments, lowered.results, operation.callee.span );
			    !lowered_values )
			{
				return std::unexpected( std::move( lowered_values.error() ) );
			}
			return lowered;
		}
		const auto* target = std::get_if<register_id>( &operation.callee.value );
		if ( !target )
		{
			return lift_context::failure( operation.callee.span,
			    "expected a function or a 64-bit address register" );
		}
		if ( auto checked = context.check_register( { *target, operation.callee.span },
		         operand_role::address, { type_class::unsigned_integer, 64 } );
		    !checked )
		{
			return std::unexpected( std::move( checked.error() ) );
		}
		if ( !operation.signature )
		{
			return lift_context::failure( operation.callee.span,
			    "indirect calls require a .callprototype or .calltargets label" );
		}
		const auto callee = indirect_signature( context, *operation.signature );
		if ( !callee )
		{
			return std::unexpected( callee.error() );
		}
		ir::indirect_call lowered{ context.read_register( *target ),
		    widths( callee->parameters ), widths( callee->results ), {}, {} };
		lowered.abi_function = callee->abi_function;
		if ( auto lowered_values = lower_values( context, operation, *callee,
		         lowered.arguments, lowered.results, operation.callee.span );
		    !lowered_values )
		{
			return std::unexpected( std::move( lowered_values.error() ) );
		}
		return lowered;
	}
}
