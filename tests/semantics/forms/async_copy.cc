#include "mbarrier.hh"

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <ostream>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace kerneldec::semantics
{
	namespace
	{
		// Both halves of each lane's shared slot start at the sentinel. After completion,
		// low ^ rotl(high, 1) distinguishes changes to either half.
		std::string fill_slot()
		{
			return "\tmov.b64 %scratch, " + std::to_string( output_sentinel )
			    + ";\n\tst.shared.u64 [%slot], %scratch;\n\tst.shared.u64 [%slot+8], "
			      "%scratch;\n\tmembar.cta;\n";
		}

		constexpr std::string_view report_slot
		    = "\tld.shared.u64 %low, [%slot];\n\tld.shared.u64 %high, [%slot+8];\n"
		      "\tshl.b64 %scratch, %high, 1;\n\tshr.b64 %high, %high, 63;\n"
		      "\tor.b64 %scratch, %scratch, %high;\n\txor.b64 %value, %low, %scratch;\n";

		using slot = std::array<std::uint8_t, 16>;

		slot sentinel_slot()
		{
			slot result{};
			for ( std::size_t index = 0; index < result.size(); ++index )
			{
				result[ index ] = static_cast<std::uint8_t>(
				    output_sentinel >> ( 8 * ( index % 8 ) ) );
			}
			return result;
		}

		// PTX ISA 9.7.10.28.3: copy `read` bytes and zero-fill the rest of `size`.
		void copy( slot& target, std::size_t offset, const input& values,
		    std::size_t source, std::size_t size, std::size_t read )
		{
			for ( std::size_t index = 0; index < size; ++index )
			{
				const auto byte = source + index;
				const auto word = byte < 8 ? values.a : values.b;
				target[ offset + index ] = index < read
				    ? static_cast<std::uint8_t>( word >> ( 8 * ( byte % 8 ) ) )
				    : 0;
			}
		}

		std::uint64_t report( const slot& value, bool high = true )
		{
			std::uint64_t low = 0;
			std::uint64_t upper = 0;
			for ( std::size_t index = 0; index < 8; ++index )
			{
				low |= std::uint64_t{ value[ index ] } << ( 8 * index );
				upper |= std::uint64_t{ value[ index + 8 ] } << ( 8 * index );
			}
			return high ? low ^ std::rotl( upper, 1 ) : low;
		}

		enum class source_kind : std::uint8_t
		{
			full,
			immediate,
			register_size,
			ignore,
		};

		struct copy_shape
		{
			std::size_t size{};
			source_kind kind{};
			std::size_t immediate{};
		};

		std::size_t source_bytes( const copy_shape& shape, const input& values )
		{
			switch ( shape.kind )
			{
			case source_kind::full:
				return shape.size;
			case source_kind::immediate:
				return shape.immediate;
			case source_kind::register_size:
				return static_cast<std::uint32_t>( values.c ) % ( shape.size + 1 );
			case source_kind::ignore:
				return ( values.c & 1 ) != 0 ? 0 : shape.size;
			}
			return 0;
		}

		form& add_form( std::vector<form>& result, std::string spelling,
		    std::string_view operands, std::string setup, std::string epilogue )
		{
			auto& item = result.emplace_back(
			    make_form( std::move( spelling ), make_scalar( 'u', 64 ), operands ) );
			item.declarations = std::string( lane_declarations );
			item.boundaries = lane_inputs();
			item.body
			    = [ setup = std::move( setup ), epilogue = std::move( epilogue ) ](
			          const form& probe, std::ostream& out )
			{
				write_lane_setup( out );
				out << fill_slot() << setup;
				write_dispatch( out, probe.instruction );
				out << "done:\n" << epilogue << "\tst.global.u64 [%out], %value;\n";
			};
			return item;
		}

		void copy_forms( std::vector<form>& result )
		{
			struct cache_shape
			{
				std::string_view cache;
				std::size_t size{};
			};
			constexpr cache_shape caches[]{
			    { ".ca", 4 }, { ".ca", 8 }, { ".ca", 16 }, { ".cg", 16 } };
			// Cache and prefetch hints do not affect the copy, so sample source shapes.
			struct hint_shape
			{
				std::string_view qualifiers;
				bool policy{};
			};
			constexpr hint_shape hint_shapes[]{ { "" }, { ".L2::cache_hint", true },
			    { ".L2::64B" }, { ".L2::128B" }, { ".L2::256B" },
			    { ".L2::cache_hint.L2::64B", true },
			    { ".L2::cache_hint.L2::128B", true },
			    { ".L2::cache_hint.L2::256B", true } };
			const std::string epilogue
			    = "\tcp.async.wait_all;\n" + std::string( report_slot );
			for ( const std::string_view space : { ".shared", ".shared::cta" } )
			{
				const auto destination
				    = space == ".shared" ? "[%slot]" : "[%slot_wide]";
				for ( const auto& cache : caches )
				{
					for ( const auto& hinted : hint_shapes )
					{
						std::vector<copy_shape> shapes{
						    { cache.size, source_kind::full },
						    { cache.size, source_kind::register_size },
						    { cache.size, source_kind::ignore } };
						for ( const std::size_t bytes :
						    { std::size_t{ 0 }, std::size_t{ 1 },
						        cache.size - 1, cache.size } )
						{
							if ( hinted.qualifiers.empty() )
							{
								shapes.push_back( { cache.size,
								    source_kind::immediate,
								    bytes } );
							}
						}
						for ( const auto& shape : shapes )
						{
							const auto size
							    = std::to_string( shape.size );
							std::string operands
							    = std::string( destination )
							    + ", [%in], " + size;
							std::string setup;
							switch ( shape.kind )
							{
							case source_kind::full:
								break;
							case source_kind::immediate:
								operands += ", "
								    + std::to_string(
								        shape.immediate );
								break;
							case source_kind::register_size:
								operands += ", %size";
								setup = "\tcvt.u32.u64 %size, "
								        "%raw_c;\n\trem.u32 %size, "
								        "%size, "
								    + std::to_string(
								        shape.size + 1 )
								    + ";\n";
								break;
							case source_kind::ignore:
								operands += ", %condition";
								break;
							}
							if ( hinted.policy )
							{
								operands += ", %policy";
								setup
								    += "\tcreatepolicy.fractional."
								       "L2::evict_last.b64 "
								       "%policy;\n";
							}
							auto& item = add_form( result,
							    "cp.async" + std::string( cache.cache )
							        + std::string( space ) + ".global"
							        + std::string( hinted.qualifiers ),
							    operands, std::move( setup ),
							    epilogue );
							item.declarations
							    += "\t.reg .b64 %policy;\n";
							// Inactive lanes keep the sentinel slot.
							item.reference = [ shape ]( const form&,
							                     std::span<const input>
							                         launch_inputs,
							                     std::size_t thread,
							                     unsigned guard_mode )
							{
								const auto& values
								    = launch_inputs[ thread ];
								auto target = sentinel_slot();
								if ( is_active(
								         values, guard_mode ) )
								{
									copy( target, 0, values, 0,
									    shape.size,
									    source_bytes(
									        shape, values ) );
								}
								return report( target );
							};
						}
					}
				}
			}
		}

		// Copies a into the low half (group 1) and b into the high half (group 2). Lanes
		// that skip the tested instruction wait for everything before reading.
		void group_forms( std::vector<form>& result )
		{
			constexpr std::string_view first
			    = "\tcp.async.ca.shared.global [%slot], [%in], 8;\n";
			constexpr std::string_view second
			    = "\tcp.async.ca.shared.global [%slot+8], [%in+8], 8;\n";
			const auto both = []( const form&, std::span<const input> launch_inputs,
			                      std::size_t thread, unsigned ) -> std::uint64_t
			{
				auto target = sentinel_slot();
				copy( target, 0, launch_inputs[ thread ], 0, 16, 16 );
				return report( target );
			};
			const auto low = []( const form&, std::span<const input> launch_inputs,
			                     std::size_t thread, unsigned ) -> std::uint64_t
			{ return launch_inputs[ thread ].a; };

			add_form( result, "cp.async.commit_group", "", std::string( first ),
			    "\t@%active cp.async.wait_group 0;\n\t@!%active cp.async.wait_all;\n"
			    "\tld.shared.u64 %value, [%slot];\n" )
			    .reference = low;
			add_form( result, "cp.async.wait_all", "",
			    std::string( first ) + std::string( second ),
			    "\t@!%active cp.async.wait_all;\n" + std::string( report_slot ) )
			    .reference = both;
			const auto grouped = std::string( first ) + "\tcp.async.commit_group;\n"
			    + std::string( second ) + "\tcp.async.commit_group;\n";
			add_form( result, "cp.async.wait_group", "0", grouped,
			    "\t@!%active cp.async.wait_all;\n" + std::string( report_slot ) )
			    .reference = both;
			add_form( result, "cp.async.wait_group", "1", grouped,
			    "\t@!%active cp.async.wait_all;\n\tld.shared.u64 %value, [%slot];\n" )
			    .reference = low;
			for ( const std::string_view pending : { "8", "9" } )
			{
				add_form( result, "cp.async.wait_group", pending, grouped,
				    "\tcp.async.wait_all;\n" + std::string( report_slot ) )
				    .reference = both;
			}
		}

		// With .noinc, count the copy completion in addition to two thread arrivals.
		// Skipped lanes substitute a thread arrival and wait for their copy directly.
		// Bits 40 and up encode the next pending count, with completion at bit 63.
		void arrive_forms( std::vector<form>& result )
		{
			for ( const bool no_increment : { false, true } )
			{
				for ( const std::string_view space :
				    { "", ".shared", ".shared::cta" } )
				{
					std::ostringstream setup;
					setup << "\tmbarrier.init.shared.b64 [%bar], "
					      << ( no_increment ? 3 : 2 )
					      << ";\n\tcp.async.ca.shared.global [%slot], [%in], "
					         "8;\n";
					std::ostringstream epilogue;
					if ( no_increment )
					{
						epilogue
						    << "\t@!%active mbarrier.arrive.shared.b64 "
						       "%state, [%bar];\n";
					}
					epilogue
					    << "\tmbarrier.arrive.shared.b64 %state, [%bar];\n"
					    << "\tmbarrier.arrive.shared.b64 %state, [%bar];\n";
					write_spin( epilogue, "%state", "spin" );
					epilogue
					    << "\t@!%active cp.async.wait_all;\n"
					    << "\tld.shared.u64 %value, [%slot];\n"
					    << "\tmbarrier.arrive.noComplete.shared.b64 %probe, "
					       "[%bar], 1;\n"
					    << "\tmbarrier.pending_count.b64 %pending, %probe;\n"
					    << "\tcvt.u64.u32 %probe, %pending;\n\tshl.b64 %probe, "
					       "%probe, 40;\n"
					    << "\txor.b64 %value, %value, %probe;\n";
					write_flag( epilogue, "%waited", 63 );
					epilogue << "\tmbarrier.inval.shared.b64 [%bar];\n";
					auto& item = add_form( result,
					    "cp.async.mbarrier.arrive"
					        + std::string( no_increment ? ".noinc" : "" )
					        + std::string( space ) + ".b64",
					    "[" + std::string( barrier_operand( space ) ) + "]",
					    setup.str(), epilogue.str() );
					item.reference
					    = [ no_increment ]( const form&,
					          std::span<const input> launch_inputs,
					          std::size_t thread, unsigned ) -> std::uint64_t
					{
						const std::uint64_t pending = no_increment ? 3 : 2;
						return ( launch_inputs[ thread ].a
						           ^ ( pending << 40 ) )
						    | ( std::uint64_t{ 1 } << 63 );
					};
				}
			}
		}
	}

	std::vector<form> async_copy_forms()
	{
		std::vector<form> result;
		copy_forms( result );
		group_forms( result );
		arrive_forms( result );
		return result;
	}
}
