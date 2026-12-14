#include <kerneldec/cuda/emit.hh>
#include <kerneldec/ptx/lift.hh>
#include <kerneldec/ptx/module.hh>

#include "cuda/structure/records.hh"

#include <gtest/gtest.h>

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace kerneldec::cuda
{
	namespace
	{
		using namespace ir;

		struct builder
		{
			ir::kernel kernel;

			builder()
			{
				kernel.name = "kernel";
			}

			void parameter( ir::width type )
			{
				const auto bytes = ir::bit_count( type ) / 8u;
				kernel.parameters.push_back( { type, bytes, bytes } );
			}

			std::uint32_t variable( ir::width type )
			{
				kernel.variables.push_back( type );
				return static_cast<std::uint32_t>( kernel.variables.size() - 1 );
			}

			ir::expression_id append(
			    ir::width type, ir::expression_operation operation )
			{
				const auto id = ir::expression_id{
				    static_cast<std::uint32_t>( kernel.expressions.size() ) };
				kernel.expressions.push_back( { type, std::move( operation ) } );
				return id;
			}

			ir::expression_id constant( std::uint64_t value )
			{
				return append( ir::width::b64, ir::constant{ value } );
			}

			ir::expression_id read( std::uint32_t index )
			{
				return append(
				    kernel.variables[ index ], ir::variable_read{ { index } } );
			}

			ir::expression_id parameter_read( std::uint32_t index )
			{
				return append( ir::width::b64, ir::parameter_read{ { index } } );
			}

			ir::expression_id global_parameter( std::uint32_t index )
			{
				return append( ir::width::b64,
				    ir::generic_to_space{
				        ir::address_space::global, parameter_read( index ) } );
			}

			ir::expression_id add( ir::expression_id left, ir::expression_id right )
			{
				return append( ir::width::b64, ir::add{ left, right } );
			}

			ir::expression_id field( ir::expression_id base, std::uint64_t offset )
			{
				return add( base, constant( offset ) );
			}

			ir::expression_id load( ir::address_space space, ir::expression_id address,
			    ir::width type,
			    ir::memory_type element = ir::memory_type::unsigned_integer )
			{
				return append( type,
				    ir::load{ space, address, ir::memory_access::weak,
				        ir::memory_scope::device, {}, element } );
			}

			void assign( std::uint32_t index, ir::expression_id value )
			{
				kernel.statements.push_back(
				    { {}, ir::assign{ { index }, value } } );
			}

			void store( ir::address_space space, ir::expression_id address,
			    ir::expression_id value )
			{
				kernel.statements.push_back(
				    { {}, ir::store{ space, address, value } } );
			}

			void label( std::uint32_t id )
			{
				kernel.statements.push_back( { {}, ir::label{ { id } } } );
			}

			void branch( std::uint32_t predicate, std::uint32_t target )
			{
				kernel.statements.push_back(
				    { ir::predicate_guard{ { predicate }, false },
				        ir::branch{ { target } } } );
			}
		};

		structure::record_plan analyze( const builder& input )
		{
			const auto plan = structure::plan( input.kernel );
			EXPECT_TRUE( plan );
			if ( !plan )
			{
				return {};
			}
			return structure::records( input.kernel, *plan );
		}

		std::vector<structure::record_field> fields_of(
		    const structure::record_plan& plan, std::uint32_t layout )
		{
			EXPECT_LT( layout, plan.layouts.size() );
			return layout < plan.layouts.size()
			    ? plan.layouts[ layout ].fields
			    : std::vector<structure::record_field>{};
		}

		struct retained
		{
			builder body;
			std::uint32_t base{};
			std::uint32_t first{};
			std::uint32_t second{};
			ir::expression_id first_address;
			ir::expression_id second_address;

			retained( std::uint64_t low, ir::width low_type, std::uint64_t high,
			    ir::width high_type )
			{
				body.parameter( ir::width::b64 );
				base = body.variable( ir::width::b64 );
				first = body.variable( low_type );
				second = body.variable( high_type );
				const auto base_read = body.read( base );
				first_address = body.field( base_read, low );
				const auto base_read_again = body.read( base );
				second_address = body.field( base_read_again, high );
				body.assign( base, body.global_parameter( 0 ) );
				body.assign( first,
				    body.load(
				        ir::address_space::global, first_address, low_type ) );
				body.assign( second,
				    body.load(
				        ir::address_space::global, second_address, high_type ) );
			}
		};

		TEST( Records, RecoversSparseFieldsOfARetainedBase )
		{
			retained input( 360, ir::width::b32, 440, ir::width::b64 );
			const auto plan = analyze( input.body );
			ASSERT_EQ( plan.layouts.size(), 1u );
			const std::vector<structure::record_field> expected{
			    { 360, ir::width::b32, ir::memory_type::unsigned_integer },
			    { 440, ir::width::b64, ir::memory_type::unsigned_integer } };
			EXPECT_EQ( fields_of( plan, 0 ), expected );

			const auto first = plan.lookup(
			    input.first_address, ir::address_space::global, ir::width::b32 );
			ASSERT_TRUE( first );
			EXPECT_EQ( first->layout, 0u );
			EXPECT_EQ( first->offset, 360u );
			const auto second = plan.lookup(
			    input.second_address, ir::address_space::global, ir::width::b64 );
			ASSERT_TRUE( second );
			EXPECT_EQ( second->offset, 440u );
			EXPECT_FALSE( plan.lookup(
			    input.first_address, ir::address_space::generic, ir::width::b32 ) );
			EXPECT_FALSE( plan.lookup(
			    input.first_address, ir::address_space::global, ir::width::b64 ) );
		}

		TEST( Records, KeepsTheGapBetweenObservedFields )
		{
			retained input( 8, ir::width::b32, 32, ir::width::b64 );
			const auto plan = analyze( input.body );
			ASSERT_EQ( plan.layouts.size(), 1u );
			EXPECT_EQ( fields_of( plan, 0 ).size(), 2u );
			EXPECT_EQ( fields_of( plan, 0 )[ 1 ].offset, 32u );
		}

		TEST( Records, CombinesLoadsAndStores )
		{
			builder body;
			body.parameter( ir::width::b64 );
			const auto base = body.variable( ir::width::b64 );
			const auto result = body.variable( ir::width::b32 );
			const auto value = body.constant( 7 );
			const auto base_read = body.read( base );
			const auto load_address = body.field( base_read, 8 );
			const auto base_read_again = body.read( base );
			const auto store_address = body.field( base_read_again, 32 );
			body.assign( base, body.global_parameter( 0 ) );
			body.assign( result,
			    body.load( ir::address_space::global, load_address, ir::width::b32 ) );
			body.store( ir::address_space::global, store_address, value );

			const auto plan = analyze( body );
			ASSERT_EQ( plan.layouts.size(), 1u );
			const std::vector<structure::record_field> expected{
			    { 8, ir::width::b32, ir::memory_type::unsigned_integer },
			    { 32, ir::width::b64, ir::memory_type::bits } };
			EXPECT_EQ( fields_of( plan, 0 ), expected );
			ASSERT_TRUE( plan.lookup(
			    load_address, ir::address_space::global, ir::width::b32 ) );
			ASSERT_TRUE( plan.lookup(
			    store_address, ir::address_space::global, ir::width::b64 ) );
		}

		TEST( Records, RejectsOneOffsetWithTwoRepresentations )
		{
			builder body;
			body.parameter( ir::width::b64 );
			const auto base = body.variable( ir::width::b64 );
			const auto narrow = body.variable( ir::width::b32 );
			const auto wide = body.variable( ir::width::b64 );
			const auto narrow_address = body.field( body.read( base ), 8 );
			const auto wide_address = body.field( body.read( base ), 8 );
			const auto other_address = body.field( body.read( base ), 32 );
			body.assign( base, body.global_parameter( 0 ) );
			body.assign( narrow,
			    body.load(
			        ir::address_space::global, narrow_address, ir::width::b32 ) );
			body.assign( wide,
			    body.load( ir::address_space::global, wide_address, ir::width::b64 ) );
			body.assign( wide,
			    body.load( ir::address_space::global, other_address, ir::width::b64 ) );

			const auto plan = analyze( body );
			EXPECT_TRUE( plan.layouts.empty() );
			EXPECT_FALSE( plan.lookup(
			    narrow_address, ir::address_space::global, ir::width::b32 ) );
		}

		TEST( Records, RejectsOverlappingFields )
		{
			retained input( 8, ir::width::b64, 12, ir::width::b32 );
			const auto plan = analyze( input.body );
			EXPECT_TRUE( plan.layouts.empty() );
		}

		TEST( Records, RejectsDenseUniformArrays )
		{
			retained input( 8, ir::width::b32, 12, ir::width::b32 );
			const auto plan = analyze( input.body );
			EXPECT_TRUE( plan.layouts.empty() );
		}

		TEST( Records, RejectsAUniformLayoutWithAdjacentNeighbors )
		{
			builder body;
			body.parameter( ir::width::b64 );
			const auto base = body.variable( ir::width::b64 );
			const auto first = body.variable( ir::width::b32 );
			const auto second = body.variable( ir::width::b32 );
			const auto third = body.variable( ir::width::b32 );
			const auto zero = body.field( body.read( base ), 0 );
			const auto spaced = body.field( body.read( base ), 8 );
			const auto adjacent = body.field( body.read( base ), 12 );
			body.assign( base, body.global_parameter( 0 ) );
			body.assign(
			    first, body.load( ir::address_space::global, zero, ir::width::b32 ) );
			body.assign( second,
			    body.load( ir::address_space::global, spaced, ir::width::b32 ) );
			body.assign( third,
			    body.load( ir::address_space::global, adjacent, ir::width::b32 ) );

			const auto plan = analyze( body );
			EXPECT_TRUE( plan.layouts.empty() );
		}

		TEST( Records, KeepsGapsBetweenUniformFields )
		{
			retained input( 8, ir::width::b32, 32, ir::width::b32 );
			const auto plan = analyze( input.body );
			ASSERT_EQ( plan.layouts.size(), 1u );
			EXPECT_EQ( fields_of( plan, 0 ).size(), 2u );
		}

		TEST( Records, RejectsAWidthUniformRunWithMixedTypeClasses )
		{
			builder body;
			body.parameter( ir::width::b64 );
			const auto base = body.variable( ir::width::b64 );
			const auto first = body.variable( ir::width::b32 );
			const auto second = body.variable( ir::width::b32 );
			const auto integer = body.field( body.read( base ), 8 );
			const auto floating = body.field( body.read( base ), 12 );
			body.assign( base, body.global_parameter( 0 ) );
			body.assign( first,
			    body.load( ir::address_space::global, integer, ir::width::b32 ) );
			body.assign( second,
			    body.load( ir::address_space::global, floating, ir::width::b32,
			        ir::memory_type::floating_point ) );

			const auto plan = analyze( body );
			EXPECT_TRUE( plan.layouts.empty() );
		}

		TEST( Records, RejectsOneObservedField )
		{
			builder body;
			body.parameter( ir::width::b64 );
			const auto base = body.variable( ir::width::b64 );
			const auto result = body.variable( ir::width::b32 );
			const auto address = body.field( body.read( base ), 8 );
			body.assign( base, body.global_parameter( 0 ) );
			body.assign( result,
			    body.load( ir::address_space::global, address, ir::width::b32 ) );

			const auto plan = analyze( body );
			EXPECT_TRUE( plan.layouts.empty() );
		}

		TEST( Records, RejectsADynamicAliasOfTheBase )
		{
			builder body;
			body.parameter( ir::width::b64 );
			body.parameter( ir::width::b64 );
			const auto base = body.variable( ir::width::b64 );
			const auto index = body.variable( ir::width::b64 );
			const auto first = body.variable( ir::width::b32 );
			const auto second = body.variable( ir::width::b64 );
			const auto dynamic = body.variable( ir::width::b32 );
			const auto low = body.field( body.read( base ), 8 );
			const auto high = body.field( body.read( base ), 16 );
			const auto dynamic_address
			    = body.add( body.read( base ), body.read( index ) );
			body.assign( base, body.global_parameter( 0 ) );
			body.assign( index, body.parameter_read( 1 ) );
			body.assign(
			    first, body.load( ir::address_space::global, low, ir::width::b32 ) );
			body.assign(
			    second, body.load( ir::address_space::global, high, ir::width::b64 ) );
			body.assign( dynamic,
			    body.load(
			        ir::address_space::global, dynamic_address, ir::width::b32 ) );

			const auto plan = analyze( body );
			EXPECT_TRUE( plan.layouts.empty() );
		}

		TEST( Records, RejectsMultipleDefinitionsOfTheBase )
		{
			builder body;
			body.parameter( ir::width::b64 );
			const auto base = body.variable( ir::width::b64 );
			const auto first = body.variable( ir::width::b32 );
			const auto second = body.variable( ir::width::b64 );
			const auto low = body.field( body.read( base ), 8 );
			const auto high = body.field( body.read( base ), 32 );
			body.assign( base, body.global_parameter( 0 ) );
			body.assign(
			    first, body.load( ir::address_space::global, low, ir::width::b32 ) );
			body.assign( base, body.global_parameter( 0 ) );
			body.assign(
			    second, body.load( ir::address_space::global, high, ir::width::b64 ) );

			const auto plan = analyze( body );
			EXPECT_TRUE( plan.layouts.empty() );
		}

		TEST( Records, RejectsAGuardedDefinitionOfTheBase )
		{
			builder body;
			body.parameter( ir::width::b64 );
			const auto base = body.variable( ir::width::b64 );
			const auto predicate = body.variable( ir::width::b1 );
			const auto first = body.variable( ir::width::b32 );
			const auto second = body.variable( ir::width::b64 );
			const auto low = body.field( body.read( base ), 8 );
			const auto high = body.field( body.read( base ), 32 );
			body.kernel.statements.push_back(
			    { ir::predicate_guard{ { predicate }, false },
			        ir::assign{ { base }, body.global_parameter( 0 ) } } );
			body.assign(
			    first, body.load( ir::address_space::global, low, ir::width::b32 ) );
			body.assign(
			    second, body.load( ir::address_space::global, high, ir::width::b64 ) );

			const auto plan = analyze( body );
			EXPECT_TRUE( plan.layouts.empty() );
		}

		TEST( Records, RejectsALabelBetweenTheDefinitionAndAnAccess )
		{
			builder body;
			body.parameter( ir::width::b64 );
			const auto base = body.variable( ir::width::b64 );
			const auto predicate = body.variable( ir::width::b1 );
			const auto first = body.variable( ir::width::b32 );
			const auto second = body.variable( ir::width::b64 );
			const auto low = body.field( body.read( base ), 8 );
			const auto high = body.field( body.read( base ), 32 );
			body.branch( predicate, 0 );
			body.assign( base, body.global_parameter( 0 ) );
			body.label( 0 );
			body.assign(
			    first, body.load( ir::address_space::global, low, ir::width::b32 ) );
			body.assign(
			    second, body.load( ir::address_space::global, high, ir::width::b64 ) );

			const auto plan = analyze( body );
			EXPECT_TRUE( plan.layouts.empty() );
		}

		TEST( Records, SeparatesAddressSpaces )
		{
			builder body;
			body.parameter( ir::width::b64 );
			const auto base = body.variable( ir::width::b64 );
			const auto first = body.variable( ir::width::b32 );
			const auto second = body.variable( ir::width::b64 );
			const auto third = body.variable( ir::width::b32 );
			const auto fourth = body.variable( ir::width::b64 );
			const auto global_low = body.field( body.read( base ), 8 );
			const auto global_high = body.field( body.read( base ), 32 );
			const auto generic_low = body.field( body.read( base ), 8 );
			const auto generic_high = body.field( body.read( base ), 32 );
			body.assign( base, body.global_parameter( 0 ) );
			body.assign( first,
			    body.load( ir::address_space::global, global_low, ir::width::b32 ) );
			body.assign( second,
			    body.load( ir::address_space::global, global_high, ir::width::b64 ) );
			body.assign( third,
			    body.load( ir::address_space::generic, generic_low, ir::width::b32 ) );
			body.assign( fourth,
			    body.load( ir::address_space::generic, generic_high, ir::width::b64 ) );

			const auto plan = analyze( body );
			ASSERT_EQ( plan.layouts.size(), 2u );
			const auto global
			    = plan.lookup( global_low, ir::address_space::global, ir::width::b32 );
			const auto generic = plan.lookup(
			    generic_low, ir::address_space::generic, ir::width::b32 );
			ASSERT_TRUE( global );
			ASSERT_TRUE( generic );
			EXPECT_EQ( global->layout, 0u );
			EXPECT_EQ( generic->layout, 1u );
			EXPECT_FALSE(
			    plan.lookup( global_low, ir::address_space::generic, ir::width::b32 ) );
		}

		TEST( Records, AcceptsAParameterBase )
		{
			builder body;
			body.parameter( ir::width::b64 );
			const auto first = body.variable( ir::width::b32 );
			const auto second = body.variable( ir::width::b64 );
			const auto low = body.field( body.parameter_read( 0 ), 8 );
			const auto high = body.field( body.parameter_read( 0 ), 32 );
			body.assign(
			    first, body.load( ir::address_space::global, low, ir::width::b32 ) );
			body.assign(
			    second, body.load( ir::address_space::global, high, ir::width::b64 ) );

			const auto plan = analyze( body );
			ASSERT_EQ( plan.layouts.size(), 1u );
			ASSERT_TRUE(
			    plan.lookup( low, ir::address_space::global, ir::width::b32 ) );
		}

		TEST( Records, AcceptsACvtaWrappedParameterBase )
		{
			builder body;
			body.parameter( ir::width::b64 );
			const auto first = body.variable( ir::width::b32 );
			const auto second = body.variable( ir::width::b64 );
			const auto low = body.field( body.global_parameter( 0 ), 8 );
			const auto high = body.field( body.global_parameter( 0 ), 32 );
			body.assign(
			    first, body.load( ir::address_space::global, low, ir::width::b32 ) );
			body.assign(
			    second, body.load( ir::address_space::global, high, ir::width::b64 ) );

			const auto plan = analyze( body );
			ASSERT_EQ( plan.layouts.size(), 1u );
			const auto access
			    = plan.lookup( low, ir::address_space::global, ir::width::b32 );
			ASSERT_TRUE( access );
			const auto* conversion = std::get_if<ir::generic_to_space>(
			    &body.kernel.expressions[ access->base.index ].operation );
			ASSERT_NE( conversion, nullptr );
			const auto* read = std::get_if<ir::parameter_read>(
			    &body.kernel.expressions[ conversion->address.index ].operation );
			ASSERT_NE( read, nullptr );
			EXPECT_EQ( read->parameter.index, 0u );
		}

		TEST( Records, AllowsRepeatedIdenticalFields )
		{
			builder body;
			body.parameter( ir::width::b64 );
			const auto base = body.variable( ir::width::b64 );
			const auto first = body.variable( ir::width::b32 );
			const auto second = body.variable( ir::width::b32 );
			const auto third = body.variable( ir::width::b64 );
			const auto repeated = body.field( body.read( base ), 8 );
			const auto again = body.field( body.read( base ), 8 );
			const auto high = body.field( body.read( base ), 32 );
			body.assign( base, body.global_parameter( 0 ) );
			body.assign( first,
			    body.load( ir::address_space::global, repeated, ir::width::b32 ) );
			body.assign(
			    second, body.load( ir::address_space::global, again, ir::width::b32 ) );
			body.assign(
			    third, body.load( ir::address_space::global, high, ir::width::b64 ) );

			const auto plan = analyze( body );
			ASSERT_EQ( plan.layouts.size(), 1u );
			EXPECT_EQ( fields_of( plan, 0 ).size(), 2u );
			const auto one
			    = plan.lookup( repeated, ir::address_space::global, ir::width::b32 );
			const auto two
			    = plan.lookup( again, ir::address_space::global, ir::width::b32 );
			ASSERT_TRUE( one );
			ASSERT_TRUE( two );
			EXPECT_EQ( one->offset, 8u );
			EXPECT_EQ( two->offset, 8u );
			EXPECT_EQ( one->layout, two->layout );
		}

		TEST( Records, RejectsWrappedOffsets )
		{
			builder body;
			body.parameter( ir::width::b64 );
			const auto base = body.variable( ir::width::b64 );
			const auto first = body.variable( ir::width::b32 );
			const auto second = body.variable( ir::width::b64 );
			const auto third = body.variable( ir::width::b32 );
			const auto low = body.field( body.read( base ), 8 );
			const auto high = body.field( body.read( base ), 32 );
			const auto wrapped
			    = body.field( body.read( base ), std::uint64_t{ 0 } - 4 );
			body.assign( base, body.global_parameter( 0 ) );
			body.assign(
			    first, body.load( ir::address_space::global, low, ir::width::b32 ) );
			body.assign(
			    second, body.load( ir::address_space::global, high, ir::width::b64 ) );
			body.assign( third,
			    body.load( ir::address_space::global, wrapped, ir::width::b32 ) );

			const auto plan = analyze( body );
			EXPECT_TRUE( plan.layouts.empty() );
		}

		TEST( Records, RejectsANegativeOffsetFromTheBase )
		{
			builder body;
			body.parameter( ir::width::b64 );
			const auto base = body.variable( ir::width::b64 );
			const auto first = body.variable( ir::width::b32 );
			const auto second = body.variable( ir::width::b64 );
			const auto third = body.variable( ir::width::b32 );
			const auto low = body.field( body.read( base ), 8 );
			const auto high = body.field( body.read( base ), 32 );
			const auto negative = body.append(
			    ir::width::b64, ir::subtract{ body.read( base ), body.constant( 4 ) } );
			body.assign( base, body.global_parameter( 0 ) );
			body.assign(
			    first, body.load( ir::address_space::global, low, ir::width::b32 ) );
			body.assign(
			    second, body.load( ir::address_space::global, high, ir::width::b64 ) );
			body.assign( third,
			    body.load( ir::address_space::global, negative, ir::width::b32 ) );

			const auto plan = analyze( body );
			EXPECT_TRUE( plan.layouts.empty() );
		}

		TEST( Records, RejectsMisalignedOffsets )
		{
			builder body;
			body.parameter( ir::width::b64 );
			const auto base = body.variable( ir::width::b64 );
			const auto first = body.variable( ir::width::b32 );
			const auto second = body.variable( ir::width::b64 );
			const auto misaligned = body.field( body.read( base ), 10 );
			const auto high = body.field( body.read( base ), 24 );
			body.assign( base, body.global_parameter( 0 ) );
			body.assign( first,
			    body.load( ir::address_space::global, misaligned, ir::width::b32 ) );
			body.assign(
			    second, body.load( ir::address_space::global, high, ir::width::b64 ) );

			const auto plan = analyze( body );
			EXPECT_TRUE( plan.layouts.empty() );
		}

		TEST( Records, RejectsOversizedPadding )
		{
			builder body;
			body.parameter( ir::width::b64 );
			const auto base = body.variable( ir::width::b64 );
			const auto first = body.variable( ir::width::b32 );
			const auto second = body.variable( ir::width::b64 );
			const auto low = body.field( body.read( base ), 8 );
			const auto far = body.field( body.read( base ), std::uint64_t{ 1 } << 20 );
			body.assign( base, body.global_parameter( 0 ) );
			body.assign(
			    first, body.load( ir::address_space::global, low, ir::width::b32 ) );
			body.assign(
			    second, body.load( ir::address_space::global, far, ir::width::b64 ) );

			const auto plan = analyze( body );
			EXPECT_TRUE( plan.layouts.empty() );
		}

		TEST( Records, IgnoresHintedAndOrderedAccesses )
		{
			builder body;
			body.parameter( ir::width::b64 );
			const auto base = body.variable( ir::width::b64 );
			const auto first = body.variable( ir::width::b32 );
			const auto second = body.variable( ir::width::b64 );
			const auto third = body.variable( ir::width::b64 );
			const auto low = body.field( body.read( base ), 8 );
			const auto high = body.field( body.read( base ), 32 );
			body.assign( base, body.global_parameter( 0 ) );
			ir::cache_hints evicting;
			evicting.level1 = ir::level1_eviction::evict_first;
			body.assign( first,
			    body.append( ir::width::b32,
			        ir::load{ ir::address_space::global, low, ir::memory_access::weak,
			            ir::memory_scope::device, evicting,
			            ir::memory_type::unsigned_integer } ) );
			body.assign( second,
			    body.append( ir::width::b64,
			        ir::load{ ir::address_space::global, high,
			            ir::memory_access::cache_global, ir::memory_scope::device, {},
			            ir::memory_type::unsigned_integer } ) );
			body.assign(
			    third, body.load( ir::address_space::global, low, ir::width::b64 ) );

			const auto plan = analyze( body );
			EXPECT_TRUE( plan.layouts.empty() );
		}

		std::string emit_text( std::string_view text, bool readable )
		{
			const auto parsed = ptx::parse_module( text );
			EXPECT_TRUE( parsed ) << parsed.error().message;
			if ( !parsed )
			{
				return {};
			}
			const auto lifted = ptx::lift( *parsed );
			EXPECT_TRUE( lifted ) << lifted.error().message;
			if ( !lifted )
			{
				return {};
			}
			const auto output = emit_cuda( *lifted, { .readable = readable } );
			EXPECT_TRUE( output ) << output.error().message;
			return output ? *output : std::string();
		}

		// gvdbMarkLeafNode: both fields share the converted base `rd4`.
		constexpr std::string_view leaf_node
		    = ".version 9.5\n.target sm_80\n.address_size 64\n"
		      ".visible .entry kernel(.param .u64 in, .param .u32 n, .param .u64 out)\n"
		      "{\n"
		      ".reg .pred %p<2>;\n.reg .b32 %r<9>;\n.reg .b64 %rd<11>;\n"
		      "ld.param.u64 %rd1, [in];\n"
		      "ld.param.u32 %r2, [n];\n"
		      "ld.param.u64 %rd2, [out];\n"
		      "mov.u32 %r3, %ntid.x;\n"
		      "mov.u32 %r4, %ctaid.x;\n"
		      "mov.u32 %r5, %tid.x;\n"
		      "mad.lo.s32 %r1, %r3, %r4, %r5;\n"
		      "setp.ge.u32 %p1, %r1, %r2;\n"
		      "@%p1 bra DONE;\n"
		      "cvta.to.global.u64 %rd3, %rd2;\n"
		      "cvta.to.global.u64 %rd4, %rd1;\n"
		      "ld.global.u64 %rd5, [%rd4+440];\n"
		      "cvta.to.global.u64 %rd6, %rd5;\n"
		      "ld.global.u32 %r6, [%rd4+360];\n"
		      "mul.lo.s32 %r7, %r6, %r1;\n"
		      "cvt.s64.s32 %rd7, %r7;\n"
		      "mul.wide.u32 %rd8, %r1, 4;\n"
		      "add.s64 %rd9, %rd3, %rd8;\n"
		      "ld.global.u32 %r8, [%rd9];\n"
		      "add.s64 %rd10, %rd7, %rd6;\n"
		      "st.global.u8 [%rd10+1], %r8;\n"
		      "DONE:\n"
		      "ret;\n"
		      "}\n";

		TEST( Records, EmitsTheGvdbLeafNodeRecord )
		{
			const auto text = emit_text( leaf_node, true );
			ASSERT_FALSE( text.empty() );
			EXPECT_TRUE( text.contains( "struct kd_record0" ) ) << text;
			EXPECT_TRUE( text.contains( "std::uint32_t field_360;" ) ) << text;
			EXPECT_TRUE( text.contains( "std::uint64_t field_440;" ) ) << text;
			EXPECT_TRUE( text.contains(
			    "static_assert(offsetof(kd_record0, field_360) == 360);" ) )
			    << text;
			EXPECT_TRUE( text.contains(
			    "static_assert(offsetof(kd_record0, field_440) == 440);" ) )
			    << text;
			EXPECT_TRUE( text.contains(
			    "kd_load_global<std::uint32_t>(rd4 + offsetof(kd_record0, "
			    "field_360))" ) )
			    << text;
			EXPECT_TRUE( text.contains(
			    "kd_load_global<std::uint64_t>(rd4 + offsetof(kd_record0, "
			    "field_440))" ) )
			    << text;
		}

		constexpr std::string_view folded_parameter
		    = ".version 9.5\n.target sm_80\n.address_size 64\n"
		      ".visible .entry kernel(.param .u64 in, .param .u64 out)\n"
		      "{\n"
		      ".reg .b32 %r<2>;\n.reg .b64 %rd<7>;\n"
		      "ld.param.u64 %rd1, [in];\n"
		      "ld.param.u64 %rd2, [out];\n"
		      "cvta.to.global.u64 %rd3, %rd1;\n"
		      "ld.global.u32 %r1, [%rd3+360];\n"
		      "cvta.to.global.u64 %rd4, %rd1;\n"
		      "ld.global.u64 %rd5, [%rd4+440];\n"
		      "cvta.to.global.u64 %rd6, %rd2;\n"
		      "st.global.u32 [%rd6], %r1;\n"
		      "ret;\n"
		      "}\n";

		TEST( Records, EmitsTheRecordOfAFoldedParameterBase )
		{
			const auto text = emit_text( folded_parameter, true );
			ASSERT_FALSE( text.empty() );
			EXPECT_TRUE( text.contains( "struct kd_record0" ) ) << text;
			EXPECT_TRUE(
			    text.contains( "kd_load_global<std::uint32_t>(kd_to_global(kd_p0) "
			                   "+ offsetof(kd_record0, field_360))" ) )
			    << text;
			EXPECT_TRUE(
			    text.contains( "kd_load_global<std::uint64_t>(kd_to_global(kd_p0) "
			                   "+ offsetof(kd_record0, field_440))" ) )
			    << text;
		}

		TEST( Records, KeepsFlatOutputOnTheByteAddress )
		{
			const auto text = emit_text( leaf_node, false );
			ASSERT_FALSE( text.empty() );
			EXPECT_FALSE( text.contains( "kd_record" ) ) << text;
			EXPECT_FALSE( text.contains( "offsetof" ) ) << text;
			EXPECT_TRUE( text.contains( "360" ) ) << text;
			EXPECT_TRUE( text.contains( "440" ) ) << text;
		}
	}
}
