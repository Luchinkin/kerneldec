// Recreated from the PTX ISA 9.5 documentation; not executed on hardware (requires sm_107a).
#include "families.hh"

#include <array>
#include <cstddef>
#include <expected>
#include <string_view>
#include <utility>
#include <vector>

namespace kerneldec::ptx
{
	namespace
	{
		using enum operand_role;

		constexpr operand_role descriptor_roles[]{ exact };

		// PTX ISA 9.7.10.31-32: PTX 9.4 on sm_107a.
		constexpr std::string_view sparse_targets[]{ "sm_107a" };

		constexpr std::array<unsigned, 2> element_sizes{ 8, 16 };
		constexpr std::array<unsigned, 2> index_sizes{ 2, 4 };
		constexpr std::array<unsigned, 7> repeats{ 1, 2, 4, 8, 16, 32, 64 };
		constexpr std::array<std::array<unsigned, 2>, 9> factors{ { { 1, 2 }, { 1, 4 },
		    { 1, 8 }, { 1, 16 }, { 2, 4 }, { 2, 8 }, { 2, 16 }, { 4, 8 }, { 4, 16 } } };

		struct spelling
		{
			char text[ 48 ]{};
			std::size_t size{};

			constexpr void append( std::string_view part )
			{
				for ( const char character : part )
				{
					text[ size++ ] = character;
				}
			}

			constexpr void append( unsigned value )
			{
				if ( value >= 10 )
				{
					append( value / 10 );
				}
				text[ size++ ] = static_cast<char>( '0' + value % 10 );
			}
		};

		constexpr spelling spell( std::string_view base, unsigned element, unsigned index,
		    unsigned source, unsigned target, unsigned repeat )
		{
			spelling result;
			result.append( base );
			result.append( ".b" );
			result.append( element );
			result.append( ".b" );
			result.append( index );
			result.append( ".sp::" );
			result.append( source );
			result.append( ":" );
			result.append( target );
			result.append( ".x" );
			result.append( repeat );
			return result;
		}

		constexpr std::size_t compress_count
		    = element_sizes.size() * index_sizes.size() * repeats.size();

		// spdecompress row order: element, index, factor, repeat.
		constexpr std::size_t decompress_count = []
		{
			std::size_t count = 0;
			for ( const auto element : element_sizes )
			{
				for ( const auto index : index_sizes )
				{
					for ( const auto& factor : factors )
					{
						for ( const auto repeat : repeats )
						{
							count += valid_decompression( element,
							             index, factor[ 0 ],
							             factor[ 1 ], repeat )
							    ? 1
							    : 0;
						}
					}
				}
			}
			return count;
		}();

		constexpr auto spellings = []
		{
			std::array<spelling, compress_count + decompress_count> result{};
			std::size_t next = 0;
			for ( const auto element : element_sizes )
			{
				for ( const auto index : index_sizes )
				{
					for ( const auto repeat : repeats )
					{
						result[ next++ ] = spell(
						    "spcompress", element, index, 2, 4, repeat );
					}
				}
			}
			for ( const auto element : element_sizes )
			{
				for ( const auto index : index_sizes )
				{
					for ( const auto& factor : factors )
					{
						for ( const auto repeat : repeats )
						{
							if ( valid_decompression( element, index,
							         factor[ 0 ], factor[ 1 ],
							         repeat ) )
							{
								result[ next++ ]
								    = spell( "spdecompress",
								        element, index, factor[ 0 ],
								        factor[ 1 ], repeat );
							}
						}
					}
				}
			}
			return result;
		}();

		constexpr auto rules = []
		{
			std::array<instruction_rule, spellings.size()> result{};
			for ( std::size_t index = 0; index < spellings.size(); ++index )
			{
				const auto& text = spellings[ index ];
				result[ index ] = { { text.text, text.size }, {},
				    index < compress_count
				        ? std::span<const operand_role>( descriptor_roles )
				        : std::span<const operand_role>(),
				    { 9, 4 }, 100, sparse_targets, true };
			}
			return result;
		}();

		std::size_t position( unsigned value, std::span<const unsigned> values )
		{
			std::size_t index = 0;
			while ( values[ index ] != value )
			{
				++index;
			}
			return index;
		}

		std::size_t decompress_index( const sparse_decompress& value )
		{
			std::size_t index = compress_count;
			for ( const auto element : element_sizes )
			{
				for ( const auto size : index_sizes )
				{
					for ( const auto& factor : factors )
					{
						for ( const auto repeat : repeats )
						{
							if ( !valid_decompression( element, size,
							         factor[ 0 ], factor[ 1 ],
							         repeat ) )
							{
								continue;
							}
							if ( element == value.element_bits
							    && size == value.index_bits
							    && factor[ 0 ] == value.source_count
							    && factor[ 1 ] == value.target_count
							    && repeat == value.repeat )
							{
								return index;
							}
							++index;
						}
					}
				}
			}
			std::unreachable();
		}

		constexpr scalar_type b32{ type_class::bit, 32 };

		std::expected<std::vector<ir::variable_id>, diagnostic> outputs(
		    lift_context& context, const register_list& list )
		{
			std::vector<ir::variable_id> result;
			result.reserve( list.registers.size() );
			for ( const auto& item : list.registers )
			{
				if ( auto checked = context.check_register( item, exact, b32 );
				    !checked )
				{
					return std::unexpected( checked.error() );
				}
				result.push_back( { item.id.index } );
			}
			return result;
		}

		std::expected<std::vector<ir::expression_id>, diagnostic> inputs(
		    lift_context& context, const register_list& list )
		{
			std::vector<ir::expression_id> result;
			result.reserve( list.registers.size() );
			for ( const auto& item : list.registers )
			{
				if ( auto checked = context.check_register( item, exact, b32 );
				    !checked )
				{
					return std::unexpected( checked.error() );
				}
				result.push_back( context.read_register( item.id ) );
			}
			return result;
		}
	}

	std::span<const instruction_rule> sparse_rules()
	{
		return rules;
	}

	instruction_view describe( const sparse_compress& value )
	{
		const auto index
		    = ( position( value.element_bits, element_sizes ) * index_sizes.size()
		          + position( value.index_bits, index_sizes ) )
		        * repeats.size()
		    + position( value.repeat, repeats );
		// The descriptor is checked as .b32 without spelling a type.
		return { &rules[ index ], { b32 }, 0, { &value.descriptor } };
	}

	instruction_view describe( const sparse_decompress& value )
	{
		return { &rules[ decompress_index( value ) ], {}, 0, {} };
	}

	// Preserve the instruction: hardware decides selection and metadata for ties and NaNs.
	lower_result lower( lift_context& context, const sparse_compress& operation )
	{
		auto metadata = outputs( context, operation.metadata );
		auto compressed = outputs( context, operation.compressed );
		auto data = inputs( context, operation.data );
		if ( !metadata || !compressed || !data )
		{
			return std::unexpected( !metadata ? metadata.error()
			        : !compressed             ? compressed.error()
			                                  : data.error() );
		}
		return ir::sparse_compress{ operation.element_bits, operation.index_bits,
		    operation.repeat, std::move( *metadata ), std::move( *compressed ),
		    std::move( *data ), context.read_register( operation.descriptor.id ) };
	}

	lower_result lower( lift_context& context, const sparse_decompress& operation )
	{
		auto data = outputs( context, operation.data );
		auto metadata = inputs( context, operation.metadata );
		auto compressed = inputs( context, operation.compressed );
		if ( !data || !metadata || !compressed )
		{
			return std::unexpected( !data ? data.error()
			        : !metadata           ? metadata.error()
			                              : compressed.error() );
		}
		return ir::sparse_decompress{ operation.element_bits, operation.index_bits,
		    operation.source_count, operation.target_count, operation.repeat,
		    std::move( *data ), std::move( *metadata ), std::move( *compressed ) };
	}
}
