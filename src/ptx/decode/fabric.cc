#include "multimem.hh"

#include "families.hh"

#include <array>
#include <cstdint>
#include <utility>

namespace kerneldec::ptx::decode
{
	namespace
	{
		bool open_bracket( context& input )
		{
			if ( input.current().kind != token_kind::left_bracket )
			{
				return input.fail( input.current().span, "expected '['" );
			}
			return input.advance();
		}

		bool close_bracket( context& input )
		{
			if ( input.current().kind != token_kind::right_bracket )
			{
				return input.fail( input.current().span, "expected ']'" );
			}
			return input.advance();
		}

		// `endpoint, offset{, counter}` inside a bracket.
		bool handle_registers( context& input, bool counted, fabric_handle& result )
		{
			if ( !input.reg( result.endpoint ) || !input.comma()
			    || !input.reg( result.offset ) )
			{
				return false;
			}
			return !counted
			    || ( input.comma() && input.reg( result.counter.emplace() ) );
		}

		bool handle( context& input, bool counted, fabric_handle& result )
		{
			return open_bracket( input ) && handle_registers( input, counted, result )
			    && close_bracket( input );
		}

		// `[map, endpoint, offset{, counter}{, override}, {coordinates}]`.
		bool tensor(
		    context& input, const fabric_qualifiers& qualifiers, fabric_tensor& result )
		{
			if ( !open_bracket( input ) || !input.reg( result.map ) || !input.comma()
			    || !handle_registers( input, qualifiers.counted, result.handle )
			    || !input.comma() )
			{
				return false;
			}
			switch ( qualifiers.attribute )
			{
			case fabric_attribute::none:
				break;
			case fabric_attribute::dimension:
				if ( !input.vector( result.sizes, 1, false ) || !input.comma() )
				{
					return false;
				}
				break;
			case fabric_attribute::dimension_stride:
				if ( !input.vector( result.sizes, qualifiers.dimensions, false )
				    || !input.comma()
				    || !input.vector(
				        result.lower_strides, qualifiers.dimensions - 1u, false )
				    || !input.comma() || !input.reg( result.upper_stride.emplace() )
				    || !input.comma() )
				{
					return false;
				}
				break;
			}
			return input.vector( result.coordinates, qualifiers.dimensions, false )
			    && close_bracket( input );
		}

		bool dimensions( mnemonic& modifiers, std::uint8_t& result )
		{
			constexpr std::array<std::string_view, 5> names{
			    "1d", "2d", "3d", "4d", "5d" };
			for ( std::size_t index = 0; index < names.size(); ++index )
			{
				if ( modifiers.consume( names[ index ] ) )
				{
					result = static_cast<std::uint8_t>( index + 1 );
					return true;
				}
			}
			return modifiers.required( "tensor dimension" );
		}

		bool transfer_qualifiers( mnemonic& modifiers, fabric_qualifiers& result )
		{
			if ( !require_modifier( modifiers, "async", "'.async'" ) )
			{
				return false;
			}
			result.tensor = modifiers.consume( "tensor" );
			result.multimem = modifiers.consume( "multimem" );
			if ( result.tensor && !dimensions( modifiers, result.dimensions ) )
			{
				return false;
			}
			if ( !require_modifier( modifiers, "shared::cta", "'.shared::cta'" ) )
			{
				return false;
			}
			result.tile = modifiers.consume( "tile" );
			if ( modifiers.consume( "mbarrier::complete_tx::bytes" ) )
			{
				result.complete_bytes = true;
			}
			else if ( !require_modifier( modifiers, "mbarrier::complete_tx::16B",
			              "'.mbarrier::complete_tx::bytes' or "
			              "'.mbarrier::complete_tx::16B'" ) )
			{
				return false;
			}
			if ( !require_modifier( modifiers, "mbarrier::report::fabric",
			         "'.mbarrier::report::fabric'" ) )
			{
				return false;
			}
			result.counted = modifiers.consume( "counted::bytes" );
			result.hinted = modifiers.consume( "L2::cache_hint" );
			result.byte_mask = modifiers.consume( "cp_mask" );
			result.address_override = modifiers.consume( "override::global_address" );
			if ( modifiers.consume( "override::global_dim" ) )
			{
				result.attribute = fabric_attribute::dimension;
			}
			else if ( !modifiers.empty()
			    && modifiers.modifier().text == "override::global_dim_stride" )
			{
				// Lower strides exist only from .2d on.
				if ( result.dimensions < 2 )
				{
					return modifiers.unsupported();
				}
				modifiers.consume( "override::global_dim_stride" );
				result.attribute = fabric_attribute::dimension_stride;
			}
			if ( !require_modifier( modifiers, "relaxed", "'.relaxed'" )
			    || !require_modifier( modifiers, "sys", "'.sys'" ) )
			{
				return false;
			}
			result.reduction = optional_reduction( modifiers );
			result.accumulator = optional_accumulator( modifiers );
			result.element = optional_element( modifiers );
			result.sync = modifiers.consume( "sync" );
			return modifiers.finish();
		}

		bool policy(
		    context& input, const fabric_qualifiers& qualifiers, fabric_instruction& value )
		{
			return !qualifiers.hinted
			    || ( input.comma() && input.source( value.policy.emplace() ) );
		}

		bool barrier( context& input, fabric_instruction& value )
		{
			return input.comma()
			    && input.address( value.barrier, memory_space::shared );
		}

		bool transfer_operands( context& input, fabric_instruction& value )
		{
			const auto& qualifiers = value.qualifiers;
			switch ( qualifiers.operation )
			{
			case fabric_operation::get:
			case fabric_operation::pull_reduce:
				if ( !input.address( value.shared, memory_space::shared )
				    || !input.comma() )
				{
					return false;
				}
				if ( qualifiers.tensor )
				{
					return tensor( input, qualifiers, value.tensor )
					    && barrier( input, value )
					    && policy( input, qualifiers, value );
				}
				if ( !handle( input, false, value.handle ) || !input.comma()
				    || !input.source( value.size ) || !barrier( input, value ) )
				{
					return false;
				}
				if ( qualifiers.operation == fabric_operation::pull_reduce )
				{
					return input.comma() && input.literal( value.count );
				}
				return policy( input, qualifiers, value );
			case fabric_operation::atom:
				return handle( input, false, value.handle ) && input.comma()
				    && input.address( value.shared, memory_space::shared )
				    && input.comma()
				    && input.address( value.atom_source, memory_space::shared )
				    && barrier( input, value )
				    && policy( input, qualifiers, value );
			default:
				break;
			}
			if ( qualifiers.tensor
			        ? !tensor( input, qualifiers, value.tensor )
			        : !handle( input, qualifiers.counted, value.handle ) )
			{
				return false;
			}
			if ( !input.comma() || !input.address( value.shared, memory_space::shared )
			    || !input.comma() || !input.source( value.size )
			    || !barrier( input, value ) )
			{
				return false;
			}
			if ( qualifiers.byte_mask
			    && ( !input.comma() || !input.source( value.byte_mask.emplace() ) ) )
			{
				return false;
			}
			return policy( input, qualifiers, value );
		}
	}

	bool decode_fabric( mnemonic& modifiers, context& input, instruction_operation& result )
	{
		fabric_instruction value{};
		value.modifier_span = remaining_modifiers( modifiers );
		auto& qualifiers = value.qualifiers;
		if ( modifiers.consume( "submit" ) )
		{
			qualifiers.operation = fabric_operation::submit;
			if ( modifiers.consume( "op_restrict::fetching" ) )
			{
				qualifiers.submission = fabric_submission::fetching;
			}
			else if ( modifiers.consume( "commit_group" ) )
			{
				qualifiers.submission = fabric_submission::commit_group;
			}
			if ( !modifiers.finish() )
			{
				return false;
			}
			result = std::move( value );
			return true;
		}
		if ( modifiers.consume( "wait" ) )
		{
			qualifiers.operation = fabric_operation::wait;
			if ( modifiers.consume( "sync_restrict::reads" ) )
			{
				qualifiers.wait_reads = true;
				if ( !modifiers.finish() )
				{
					return false;
				}
			}
			else if ( !require_modifier( modifiers, "sync_restrict::read",
			              "'.sync_restrict::read' or '.sync_restrict::reads'" )
			    || !modifiers.finish() || !input.literal( value.count ) )
			{
				return false;
			}
			result = std::move( value );
			return true;
		}
		constexpr std::array operations{
		    std::pair{ std::string_view( "try_get" ), fabric_operation::get },
		    std::pair{ std::string_view( "try_put" ), fabric_operation::put },
		    std::pair{ std::string_view( "try_red" ), fabric_operation::reduce },
		    std::pair{ std::string_view( "try_pullred" ), fabric_operation::pull_reduce },
		    std::pair{ std::string_view( "try_atom" ), fabric_operation::atom } };
		bool found = false;
		for ( const auto& [ name, operation ] : operations )
		{
			if ( modifiers.consume( name ) )
			{
				qualifiers.operation = operation;
				found = true;
				break;
			}
		}
		if ( !found )
		{
			return modifiers.required( "fabric operation" );
		}
		if ( !transfer_qualifiers( modifiers, qualifiers )
		    || !transfer_operands( input, value ) )
		{
			return false;
		}
		result = std::move( value );
		return true;
	}
}
