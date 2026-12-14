#include "multimem.hh"

#include "families.hh"

#include <array>
#include <cstdint>
#include <utility>

namespace kerneldec::ptx::decode
{
	source_span remaining_modifiers( const mnemonic& modifiers )
	{
		if ( modifiers.empty() )
		{
			return {};
		}
		const auto first = modifiers.modifier().span;
		auto end = first.offset + first.length;
		for ( auto rest = modifiers; !rest.empty(); rest.consume( rest.modifier().text ) )
		{
			end = rest.modifier().span.offset + rest.modifier().span.length;
		}
		return { first.offset, end - first.offset };
	}

	bool require_modifier( mnemonic& modifiers, std::string_view name, std::string_view what )
	{
		return modifiers.consume( name ) || modifiers.required( what );
	}

	multimem_reduction optional_reduction( mnemonic& modifiers )
	{
		constexpr std::array names{
		    std::pair{ std::string_view( "add" ), multimem_reduction::add },
		    std::pair{ std::string_view( "min" ), multimem_reduction::minimum },
		    std::pair{ std::string_view( "max" ), multimem_reduction::maximum },
		    std::pair{ std::string_view( "inc" ), multimem_reduction::increment },
		    std::pair{ std::string_view( "dec" ), multimem_reduction::decrement },
		    std::pair{ std::string_view( "and" ), multimem_reduction::bitwise_and },
		    std::pair{ std::string_view( "or" ), multimem_reduction::bitwise_or },
		    std::pair{ std::string_view( "xor" ), multimem_reduction::bitwise_xor },
		    std::pair{ std::string_view( "exch" ), multimem_reduction::exchange },
		    std::pair{ std::string_view( "cas" ), multimem_reduction::compare_exchange } };
		for ( const auto& [ name, value ] : names )
		{
			if ( modifiers.consume( name ) )
			{
				return value;
			}
		}
		return multimem_reduction::none;
	}

	multimem_accumulator optional_accumulator( mnemonic& modifiers )
	{
		if ( modifiers.consume( "acc::f32" ) )
		{
			return multimem_accumulator::f32;
		}
		if ( modifiers.consume( "acc::f16" ) )
		{
			return multimem_accumulator::f16;
		}
		return multimem_accumulator::none;
	}

	std::optional<multimem_element> optional_element( mnemonic& modifiers )
	{
		using enum multimem_element;
		constexpr std::array names{ std::pair{ std::string_view( "b8" ), b8 },
		    std::pair{ std::string_view( "b16" ), b16 },
		    std::pair{ std::string_view( "b32" ), b32 },
		    std::pair{ std::string_view( "b64" ), b64 },
		    std::pair{ std::string_view( "b128" ), b128 },
		    std::pair{ std::string_view( "u8" ), u8 },
		    std::pair{ std::string_view( "u16" ), u16 },
		    std::pair{ std::string_view( "u32" ), u32 },
		    std::pair{ std::string_view( "u64" ), u64 },
		    std::pair{ std::string_view( "s8" ), s8 },
		    std::pair{ std::string_view( "s16" ), s16 },
		    std::pair{ std::string_view( "s32" ), s32 },
		    std::pair{ std::string_view( "s64" ), s64 },
		    std::pair{ std::string_view( "f16" ), f16 },
		    std::pair{ std::string_view( "f16x2" ), f16x2 },
		    std::pair{ std::string_view( "bf16" ), bf16 },
		    std::pair{ std::string_view( "bf16x2" ), bf16x2 },
		    std::pair{ std::string_view( "f32" ), f32 },
		    std::pair{ std::string_view( "f64" ), f64 },
		    std::pair{ std::string_view( "e5m2" ), e5m2 },
		    std::pair{ std::string_view( "e5m2x2" ), e5m2x2 },
		    std::pair{ std::string_view( "e5m2x4" ), e5m2x4 },
		    std::pair{ std::string_view( "e4m3" ), e4m3 },
		    std::pair{ std::string_view( "e4m3x2" ), e4m3x2 },
		    std::pair{ std::string_view( "e4m3x4" ), e4m3x4 } };
		for ( const auto& [ name, value ] : names )
		{
			if ( modifiers.consume( name ) )
			{
				return value;
			}
		}
		return std::nullopt;
	}

	namespace
	{
		void semantics( mnemonic& modifiers, multimem_qualifiers& qualifiers )
		{
			constexpr std::array orders{
			    std::pair{ std::string_view( "weak" ), multimem_semantics::weak },
			    std::pair{ std::string_view( "relaxed" ), multimem_semantics::relaxed },
			    std::pair{ std::string_view( "acquire" ), multimem_semantics::acquire },
			    std::pair{
			        std::string_view( "release" ), multimem_semantics::release } };
			for ( const auto& [ name, value ] : orders )
			{
				if ( modifiers.consume( name ) )
				{
					qualifiers.semantics = value;
					break;
				}
			}
			constexpr std::array scopes{
			    std::pair{ std::string_view( "cta" ), multimem_scope::cta },
			    std::pair{ std::string_view( "cluster" ), multimem_scope::cluster },
			    std::pair{ std::string_view( "gpu" ), multimem_scope::gpu },
			    std::pair{ std::string_view( "sys" ), multimem_scope::sys } };
			for ( const auto& [ name, value ] : scopes )
			{
				if ( modifiers.consume( name ) )
				{
					qualifiers.scope = value;
					break;
				}
			}
		}

		bool operation( mnemonic& modifiers, multimem_operation& result )
		{
			if ( modifiers.consume( "ld_reduce" ) )
			{
				result = multimem_operation::load_reduce;
				return true;
			}
			if ( modifiers.consume( "st" ) )
			{
				result = modifiers.consume( "async" )
				    ? multimem_operation::store_async
				    : multimem_operation::store;
				return true;
			}
			if ( modifiers.consume( "red" ) )
			{
				result = modifiers.consume( "async" )
				    ? multimem_operation::reduce_async
				    : multimem_operation::reduce;
				return true;
			}
			if ( !modifiers.consume( "cp" ) )
			{
				return modifiers.required( "multimem operation" );
			}
			result = modifiers.consume( "reduce" ) ? multimem_operation::bulk_reduce
			                                       : multimem_operation::bulk_copy;
			return require_modifier( modifiers, "async", "'.async'" )
			    && require_modifier( modifiers, "bulk", "'.bulk'" );
		}

		bool qualifiers( mnemonic& modifiers, multimem_qualifiers& result )
		{
			if ( !operation( modifiers, result.operation ) )
			{
				return false;
			}
			semantics( modifiers, result );
			const bool bulk = result.operation == multimem_operation::bulk_copy
			    || result.operation == multimem_operation::bulk_reduce;
			if ( bulk )
			{
				if ( !require_modifier( modifiers, "global", "'.global'" )
				    || !require_modifier(
				        modifiers, "shared::cta", "'.shared::cta'" )
				    || !require_modifier(
				        modifiers, "bulk_group", "'.bulk_group'" ) )
				{
					return false;
				}
				result.global = true;
				result.byte_mask = modifiers.consume( "cp_mask" );
			}
			else
			{
				result.global = modifiers.consume( "global" );
			}
			result.reduction = optional_reduction( modifiers );
			result.no_flush = modifiers.consume( "noftz" );
			result.accumulator = optional_accumulator( modifiers );
			if ( modifiers.consume( "v2" ) )
			{
				result.vector = 2;
			}
			else if ( modifiers.consume( "v4" ) )
			{
				result.vector = 4;
			}
			else if ( modifiers.consume( "v8" ) )
			{
				result.vector = 8;
			}
			result.element = optional_element( modifiers );
			if ( !result.element && result.operation != multimem_operation::bulk_copy )
			{
				return modifiers.required( "type" );
			}
			return modifiers.finish();
		}

		bool values( context& input, multimem_instruction& value )
		{
			if ( value.qualifiers.vector != 0 )
			{
				return input.vector( value.values, value.qualifiers.vector, false );
			}
			return input.source( value.value );
		}
	}

	bool decode_multimem( mnemonic& modifiers, context& input, instruction_operation& result )
	{
		multimem_instruction value{};
		value.modifier_span = remaining_modifiers( modifiers );
		auto& qualifier = value.qualifiers;
		if ( !qualifiers( modifiers, qualifier ) )
		{
			return false;
		}
		const auto space = qualifier.global ? memory_space::global : memory_space::generic;
		switch ( qualifier.operation )
		{
		case multimem_operation::load_reduce:
			if ( qualifier.vector != 0
			        ? !input.vector( value.values, qualifier.vector, false )
			        : !input.reg( value.result ) )
			{
				return false;
			}
			if ( !input.comma() || !input.address( value.address, space ) )
			{
				return false;
			}
			break;
		case multimem_operation::bulk_copy:
		case multimem_operation::bulk_reduce:
			if ( !input.address( value.address, memory_space::global ) || !input.comma()
			    || !input.address( value.source, memory_space::shared )
			    || !input.comma() || !input.source( value.size ) )
			{
				return false;
			}
			if ( qualifier.byte_mask
			    && ( !input.comma() || !input.source( value.byte_mask.emplace() ) ) )
			{
				return false;
			}
			break;
		default:
			if ( !input.address( value.address, space ) || !input.comma()
			    || !values( input, value ) )
			{
				return false;
			}
			break;
		}
		result = std::move( value );
		return true;
	}
}
