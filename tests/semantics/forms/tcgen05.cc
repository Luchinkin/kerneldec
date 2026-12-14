// Recreated from the PTX ISA 9.5 documentation; not executed on hardware (requires sm_100a, sm_101a/sm_110a, sm_103a or their sm_100f/sm_110f families).
#include "families.hh"

#include <cstddef>
#include <ostream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace kerneldec::semantics
{
	namespace
	{
		// Compile-only probes (PTX ISA 9.7.18). Runtime inputs prevent constant
		// folding, and the output consumes tcgen05.ld results to keep the loads live.
		struct probe
		{
			std::string spelling;
			std::string operands;
			unsigned registers{};
			bool loads{};
			unsigned target = 100;
			char variant = 'a';
			// tcgen05.ld.spcompress mdata registers %md<N>, and the tcgen05.ld.red redval %red.
			unsigned metadata{};
			bool reduces{};
		};

		std::string list( std::string_view prefix, unsigned count )
		{
			std::string result = "{";
			for ( unsigned index = 0; index < count; ++index )
			{
				result += index == 0 ? "" : ", ";
				result += prefix;
				result += std::to_string( index );
			}
			return result + "}";
		}

		std::string group( unsigned cta )
		{
			return ".cta_group::" + std::to_string( cta );
		}

		void memory_management( std::vector<probe>& result )
		{
			for ( const unsigned cta : { 1u, 2u } )
			{
				for ( const bool exclusive : { false, true } )
				{
					const std::string head = exclusive ? ".exclusive" : "";
					const std::string alloc = "tcgen05.alloc" + head
					    + group( cta ) + ".sync.aligned";
					result.push_back( { alloc + ".shared::cta.b32",
					    "[tmem_slot], %columns" } );
					result.push_back(
					    { alloc + ".shared::cta.b32", "[%slot32], 64" } );
					result.push_back( { alloc + ".shared::cta.b32",
					    "[%slot_shared+0], 32" } );
					result.push_back(
					    { alloc + ".b32", "[%slot_generic], %columns" } );
					const std::string dealloc = "tcgen05.dealloc" + head
					    + group( cta ) + ".sync.aligned.b32";
					result.push_back( { dealloc, "%taddr, %columns" } );
					result.push_back( { dealloc, "%taddr, 128" } );
				}
				result.push_back( { "tcgen05.relinquish_alloc_permit" + group( cta )
				        + ".sync.aligned",
				    "" } );
			}
		}

		void data_movement( std::vector<probe>& result )
		{
			const std::pair<std::string_view, unsigned> shapes[]{ { "16x64b", 1 },
			    { "16x128b", 2 }, { "16x256b", 4 }, { "32x32b", 1 },
			    { "16x32bx2", 1 } };
			std::size_t counter = 0;
			for ( const bool load : { true, false } )
			{
				for ( const auto& [ shape, factor ] : shapes )
				{
					for ( unsigned repeat = 1; repeat * factor <= 128;
					    repeat *= 2 )
					{
						for ( const bool packed : { false, true } )
						{
							const auto count = repeat * factor;
							const std::string spelling
							    = std::string( load ? "tcgen05.ld"
							                        : "tcgen05.st" )
							    + ".sync.aligned."
							    + std::string( shape ) + ".x"
							    + std::to_string( repeat )
							    + ( packed ? ( load ? ".pack::16b"
							                        : ".unpack::16b" )
							               : "" )
							    + ".b32";
							const std::string address
							    = ++counter % 3 == 0 ? "[%taddr+16]"
							                         : "[%taddr]";
							const std::string split
							    = shape == "16x32bx2" ? ", "
							        + std::to_string(
							            ( counter % 3 ) * 16 )
							                          : "";
							const auto values = list( "%v", count );
							result.push_back( { spelling,
							    load ? values + ", " + address + split
							         : address + split + ", " + values,
							    count, load } );
						}
					}
				}
			}
			const std::pair<std::string_view, std::string_view> copies[]{
			    { "128x256b", "" }, { "4x256b", "" }, { "128x128b", "" },
			    { "64x128b", ".warpx2::02_13" }, { "64x128b", ".warpx2::01_23" },
			    { "32x128b", ".warpx4" } };
			for ( const unsigned cta : { 1u, 2u } )
			{
				for ( const auto& [ shape, multicast ] : copies )
				{
					for ( const std::string_view format :
					    { "", ".b8x16.b6x16_p32", ".b8x16.b4x16_p64" } )
					{
						result.push_back( { "tcgen05.cp" + group( cta )
						        + "." + std::string( shape )
						        + std::string( multicast )
						        + std::string( format ),
						    "[%taddr], %desc_a" } );
					}
				}
				result.push_back(
				    { "tcgen05.shift" + group( cta ) + ".down", "[%taddr]" } );
			}
		}

		void synchronization( std::vector<probe>& result )
		{
			result.push_back( { "tcgen05.wait::ld.sync.aligned", "" } );
			result.push_back( { "tcgen05.wait::st.sync.aligned", "" } );
			result.push_back( { "tcgen05.fence::before_thread_sync", "" } );
			result.push_back( { "tcgen05.fence::after_thread_sync", "" } );
			for ( const unsigned cta : { 1u, 2u } )
			{
				const std::string head
				    = "tcgen05.commit" + group( cta ) + ".mbarrier::arrive::one";
				for ( const std::string_view mask :
				    { "", ".multicast::cluster", ".multicast::cluster::16b" } )
				{
					const std::string tail = mask.empty() ? "" : ", %cta_mask";
					result.push_back( { head + ".shared::cluster"
					        + std::string( mask ) + ".b64",
					    "[tmem_barrier]" + tail } );
					result.push_back( { head + ".shared::cluster"
					        + std::string( mask ) + ".b64",
					    "[%barrier32]"
					        + ( mask.empty() ? "" : std::string( ", 5" ) ) } );
					result.push_back( { head + std::string( mask ) + ".b64",
					    "[%barrier_generic]" + tail } );
				}
			}
		}

		constexpr std::string_view usages[]{ "fill", "use", "lastuse", "discard" };

		// [d], A, b-desc{, [sp-meta]}, idesc
		std::string matrices( bool tensor_a, bool sparse )
		{
			return std::string( "[%taddr], " ) + ( tensor_a ? "[%tmem_a]" : "%desc_a" )
			    + ", %desc_b" + ( sparse ? ", [%meta]" : "" ) + ", %idesc";
		}

		void weight_stationary( std::vector<probe>& result )
		{
			std::size_t counter = 0;
			for ( const bool sparse : { false, true } )
			{
				for ( const std::string_view kind :
				    { "f16", "tf32", "f8f6f4", "i8" } )
				{
					std::vector<std::string> collectors{ "" };
					for ( unsigned buffer = 0; buffer < 4; ++buffer )
					{
						for ( const auto usage : usages )
						{
							collectors.push_back( ".collector::b"
							    + std::to_string( buffer )
							    + "::" + std::string( usage ) );
						}
					}
					for ( const auto& collector : collectors )
					{
						const auto spelling
						    = std::string( "tcgen05.mma.ws" )
						    + ( sparse ? ".sp" : "" )
						    + ".cta_group::1.kind::" + std::string( kind )
						    + collector;
						const bool tensor_a = ++counter % 2 == 0;
						result.push_back( { spelling,
						    matrices( tensor_a, sparse ) + ", %enable"
						        + ( counter % 3 == 0 ? ", %zero_mask"
						                             : "" ) } );
					}
				}
			}
		}

		void plain_mma( std::vector<probe>& result )
		{
			for ( const bool sparse : { false, true } )
			{
				for ( const unsigned cta : { 1u, 2u } )
				{
					const auto lanes = list( "%mask", cta * 4 );
					for ( const std::string_view kind :
					    { "f16", "tf32", "f8f6f4", "i8" } )
					{
						const bool scalable
						    = kind == "f16" || kind == "tf32";
						for ( const bool ashift : { false, true } )
						{
							std::vector<std::string> collectors{ "" };
							for ( const auto usage : usages )
							{
								if ( !ashift
								    || ( usage != "fill"
								        && usage != "use" ) )
								{
									collectors.push_back(
									    ".collector::a::"
									    + std::string(
									        usage ) );
								}
							}
							for ( const auto& collector : collectors )
							{
								const auto spelling
								    = std::string( "tcgen05.mma" )
								    + ( sparse ? ".sp" : "" )
								    + group( cta ) + ".kind::"
								    + std::string( kind )
								    + ( ashift ? ".ashift" : "" )
								    + collector;
								result.push_back( { spelling,
								    matrices( ashift, sparse )
								        + ", %enable" } );
								if ( !collector.empty() || ashift )
								{
									continue;
								}
								result.push_back( { spelling,
								    matrices( true, sparse ) + ", "
								        + lanes + ", %enable" } );
								result.push_back( { spelling,
								    matrices( false, sparse ) + ", "
								        + lanes + ", 1" } );
								if ( scalable )
								{
									result.push_back(
									    { spelling,
									        matrices(
									            false, sparse )
									            + ", %enable, "
									              "3" } );
									result.push_back(
									    { spelling,
									        matrices(
									            true, sparse )
									            + ", " + lanes
									            + ", %enable, "
									              "15" } );
									result.push_back(
									    { spelling,
									        matrices(
									            false, sparse )
									            + ", " + lanes
									            + ", %enable, "
									              "0" } );
								}
							}
						}
					}
				}
			}
		}

		void block_scaled_mma( std::vector<probe>& result )
		{
			const std::pair<std::string_view, std::string_view> scaled[]{
			    { "mxf8f6f4", "" }, { "mxf8f6f4", ".scale_vec::1X" },
			    { "mxf8f6f4", ".block32" }, { "mxf4", "" },
			    { "mxf4", ".scale_vec::2X" }, { "mxf4", ".block32" },
			    { "mxf4nvf4", ".scale_vec::2X" }, { "mxf4nvf4", ".scale_vec::4X" },
			    { "mxf4nvf4", ".block16" }, { "mxf4nvf4", ".block32" } };
			for ( const bool sparse : { false, true } )
			{
				for ( const unsigned cta : { 1u, 2u } )
				{
					for ( const auto& [ kind, scale ] : scaled )
					{
						std::vector<std::string> collectors{ "" };
						for ( const auto usage : usages )
						{
							collectors.push_back( ".collector::a::"
							    + std::string( usage ) );
						}
						for ( const auto& collector : collectors )
						{
							const auto spelling
							    = std::string( "tcgen05.mma" )
							    + ( sparse ? ".sp" : "" ) + group( cta )
							    + ".kind::" + std::string( kind )
							    + ".block_scale" + std::string( scale )
							    + collector;
							for ( const bool tensor_a :
							    { false, true } )
							{
								result.push_back( { spelling,
								    matrices( tensor_a, sparse )
								        + ", [%scale_a], "
								          "[%scale_b], %enable" } );
							}
						}
					}
				}
			}
		}

		void other_targets( std::vector<probe>& result )
		{
			result.push_back(
			    { "tcgen05.shift.cta_group::1.down", "[%taddr]", 0, false, 103 } );
			result.push_back(
			    { "tcgen05.mma.sp.cta_group::1.kind::mxf4.block_scale.block32",
			        matrices( false, true ) + ", [%scale_a], [%scale_b], %enable", 0,
			        false, 103 } );
			result.push_back( { "tcgen05.mma.cta_group::1.kind::i8",
			    matrices( false, false ) + ", %enable", 0, false, 110 } );
			result.push_back( { "tcgen05.ld.sync.aligned.32x32b.x2.b32",
			    "{%v0, %v1}, [%taddr]", 2, true, 100, 'f' } );
			result.push_back( { "tcgen05.mma.cta_group::1.kind::f16",
			    matrices( false, false ) + ", %enable, 7", 0, false, 103 } );
		}

		// tcgen05.ld.red (sm_103f/sm_110f; spelled `.type.redOp{.abs}{.NaN}`) and
		// tcgen05.ld{.red}.spcompress (sm_107a).
		void reduction_loads( std::vector<probe>& result )
		{
			std::size_t counter = 0;
			for ( const std::string_view shape : { "32x32b", "16x32bx2" } )
			{
				for ( unsigned repeat = 2; repeat <= 128; repeat *= 2 )
				{
					for ( const std::string_view type :
					    { "u32", "s32", "f32" } )
					{
						for ( const std::string_view operation :
						    { "min", "max" } )
						{
							for ( const std::string_view tail :
							    { "", ".abs", ".NaN", ".abs.NaN" } )
							{
								if ( type != "f32"
								    && !tail.empty() )
								{
									continue;
								}
								const auto spelling
								    = "tcgen05.ld.red.sync.aligned."
								    + std::string( shape ) + ".x"
								    + std::to_string( repeat ) + "."
								    + std::string( type ) + "."
								    + std::string( operation )
								    + std::string( tail );
								const std::string address
								    = ++counter % 3 == 0
								    ? "[%taddr+32]"
								    : "[%taddr]";
								const std::string split
								    = shape == "16x32bx2" ? ", "
								        + std::to_string(
								            ( counter % 4 ) * 8 )
								                          : "";
								const bool family_110
								    = counter % 5 == 0;
								result.push_back( { spelling,
								    list( "%v", repeat )
								        + ", %red, " + address
								        + split,
								    repeat, true,
								    family_110 ? 110u : 103u, 'f',
								    0, true } );
							}
						}
					}
				}
			}
			for ( const bool reduce : { false, true } )
			{
				for ( unsigned repeat = 4; repeat <= 128; repeat *= 2 )
				{
					for ( const std::string_view operation : { "min", "max" } )
					{
						for ( const std::string_view tail :
						    { "", ".abs", ".NaN", ".abs.NaN" } )
						{
							if ( !reduce && tail.ends_with( "NaN" ) )
							{
								continue;
							}
							const auto spelling
							    = std::string( reduce ? "tcgen05.ld.red"
							                          : "tcgen05.ld" )
							    + ".spcompress.sync.aligned.32x32b.x"
							    + std::to_string( repeat ) + "."
							    + std::string( operation ) + ".sp::2:4"
							    + std::string( tail ) + ".f32.b2";
							const unsigned metadata
							    = ( repeat + 31 ) / 32;
							result.push_back( { spelling,
							    list( "%md", metadata ) + ", "
							        + list( "%v", repeat / 2 )
							        + ( reduce ? ", %red" : "" )
							        + ", [%taddr]",
							    repeat / 2, true, 107, 'a', metadata,
							    reduce } );
						}
					}
				}
			}
		}

		// tcgen05.commit .multicast::cluster::32b (32-bit ctaMask) and
		// .sync_restrict::shared::read::mma::a (sm_107f).
		void sm107_commits( std::vector<probe>& result )
		{
			for ( const unsigned cta : { 1u, 2u } )
			{
				for ( const bool restricted : { false, true } )
				{
					for ( const std::string_view mask :
					    { "", ".multicast::cluster", ".multicast::cluster::16b",
					        ".multicast::cluster::32b" } )
					{
						if ( !restricted
						    && mask != ".multicast::cluster::32b" )
						{
							continue;
						}
						const std::string head = "tcgen05.commit"
						    + group( cta ) + ".mbarrier::arrive::one"
						    + ( restricted
						            ? ".sync_restrict::shared::read::mma::a"
						            : "" );
						const std::string tail = mask.empty() ? ""
						    : mask.ends_with( "32b" )         ? ", %mask32"
						                              : ", %cta_mask";
						result.push_back( { head + ".shared::cluster"
						        + std::string( mask ) + ".b64",
						    "[tmem_barrier]" + tail, 0, false, 107, 'f' } );
						result.push_back(
						    { head + std::string( mask ) + ".b64",
						        "[%barrier_generic]" + tail, 0, false, 107,
						        'f' } );
					}
				}
			}
		}

		// tcgen05.mma{.sp}{.ws} with .kind::ti16, .collector::b::*, and .decompress::lut::b
		// (sm_107f; sm_107a with the sparse .kind::mxf4/.kind::mxf4nvf4 forms).
		void sm107_mma( std::vector<probe>& result )
		{
			std::size_t counter = 0;
			for ( const bool sparse : { false, true } )
			{
				const std::string sp = sparse ? ".sp" : "";
				std::vector<std::string> collectors{ "" };
				for ( unsigned buffer = 0; buffer < 4; ++buffer )
				{
					for ( const auto usage : usages )
					{
						collectors.push_back( ".collector::b"
						    + std::to_string( buffer )
						    + "::" + std::string( usage ) );
					}
				}
				for ( const auto& collector : collectors )
				{
					const bool tensor_a = ++counter % 2 == 0;
					result.push_back( { "tcgen05.mma.ws" + sp
					        + ".cta_group::1.kind::ti16" + collector,
					    matrices( tensor_a, sparse ) + ", %enable"
					        + ( counter % 3 == 0 ? ", %zero_mask" : "" ),
					    0, false, 107, 'f' } );
				}
			}
			std::vector<std::string> optional{ "" };
			for ( const auto usage : usages )
			{
				optional.push_back( std::string( usage ) );
			}
			const auto collector
			    = []( std::string_view buffer, const std::string& usage )
			{
				return usage.empty()
				    ? std::string{}
				    : ".collector::" + std::string( buffer ) + "::" + usage;
			};
			for ( const bool sparse : { false, true } )
			{
				for ( const unsigned cta : { 1u, 2u } )
				{
					const auto lanes = list( "%mask", cta * 4 );
					const std::string head = std::string( "tcgen05.mma" )
					    + ( sparse ? ".sp" : "" ) + group( cta );
					for ( const std::string_view kind :
					    { "f16", "tf32", "f8f6f4", "ti16" } )
					{
						for ( const bool ashift : { false, true } )
						{
							for ( const auto& usage_a : optional )
							{
								if ( ashift
								    && ( usage_a == "fill"
								        || usage_a == "use" ) )
								{
									continue;
								}
								for ( const auto& usage_b :
								    optional )
								{
									// plain_mma covers forms without collector_b.
									// Except for .kind::ti16, collector_b follows collector_a or .ashift.
									const bool ti16
									    = kind == "ti16";
									if ( usage_b.empty()
									    || ( !ti16
									        && usage_a.empty()
									        && !ashift ) )
									{
										continue;
									}
									const auto spelling = head
									    + ".kind::"
									    + std::string( kind )
									    + ( ashift ? ".ashift"
									               : "" )
									    + collector(
									        "a", usage_a )
									    + collector(
									        "b", usage_b );
									const bool tensor_a = ashift
									    || ++counter % 2 == 0;
									std::string tail
									    = counter % 3 == 0
									    ? ", " + lanes
									        + ", %enable"
									    : ", %enable";
									if ( !ti16
									    && kind != "f8f6f4"
									    && counter % 5 == 0 )
									{
										tail += ", 3";
									}
									result.push_back(
									    { spelling,
									        matrices( tensor_a,
									            sparse )
									            + tail,
									        0, false, 107,
									        'f' } );
								}
							}
						}
					}
					const std::pair<std::string_view, std::string_view>
					    scaled[]{ { "mxf8f6f4", "" },
					        { "mxf8f6f4", ".block32" }, { "mxf4", "" },
					        { "mxf4", ".block32" }, { "mxf4nvf4", ".block16" },
					        { "mxf4nvf4", ".block32" } };
					for ( const auto& [ kind, scale ] : scaled )
					{
						const bool fp4 = kind != "mxf8f6f4";
						for ( const auto& usage_a : optional )
						{
							for ( const auto& usage_b : optional )
							{
								if ( usage_a.empty()
								    || usage_b.empty() )
								{
									continue;
								}
								result.push_back( { head + ".kind::"
								        + std::string( kind )
								        + ".block_scale"
								        + std::string( scale )
								        + collector( "a", usage_a )
								        + collector( "b", usage_b ),
								    matrices(
								        ++counter % 2 == 0, sparse )
								        + ", [%scale_a], "
								          "[%scale_b], %enable",
								    0, false, 107,
								    sparse && fp4 ? 'a' : 'f' } );
							}
						}
					}
					if ( sparse )
					{
						continue;
					}
					for ( const std::string_view kind :
					    { ".kind::f8f6f4.decompress::lut::b",
					        ".kind::mxf8f6f4.block_scale.decompress::lut::b",
					        ".kind::mxf8f6f4.block_scale.decompress::lut::b."
					        "block32" } )
					{
						const bool scaled_kind
						    = kind.starts_with( ".kind::mxf8f6f4" );
						for ( const auto& usage_a : optional )
						{
							for ( const auto& usage_b : optional )
							{
								const bool tensor_a
								    = ++counter % 2 == 0;
								const std::string matrices_text
								    = std::string( "[%taddr], " )
								    + ( tensor_a ? "[%tmem_a]"
								                 : "%desc_a" )
								    + ", %desc_b, [%lut], %idesc";
								const std::string tail = scaled_kind
								    ? ", [%scale_a], [%scale_b], "
								      "%enable"
								    : counter % 3 == 0
								    ? ", " + lanes + ", %enable"
								    : ", %enable";
								result.push_back( { head
								        + std::string( kind )
								        + collector( "a", usage_a )
								        + collector( "b", usage_b ),
								    matrices_text + tail, 0, false,
								    107, 'f' } );
							}
						}
					}
				}
			}
		}

		void write_body( const form& item, std::ostream& out, const probe& value )
		{
			out << "\tmov.u64 %memory, tmem_slot;\n\tcvt.u32.u64 %slot32, %memory;\n"
			    << "\tmov.u64 %slot_shared, %memory;\n"
			    << "\tcvta.shared.u64 %slot_generic, %memory;\n"
			    << "\tmov.u64 %memory, tmem_barrier;\n\tcvt.u32.u64 %barrier32, "
			       "%memory;\n"
			    << "\tcvta.shared.u64 %barrier_generic, %memory;\n"
			    << "\tcvt.u32.u64 %taddr, %raw_a;\n\tcvt.u32.u64 %tmem_a, %raw_b;\n"
			    << "\tcvt.u32.u64 %meta, %raw_c;\n\tadd.u32 %scale_a, %taddr, 64;\n"
			    << "\tadd.u32 %scale_b, %taddr, 96;\n\tcvt.u32.u64 %idesc, %raw_b;\n"
			    << "\tand.b32 %columns, %idesc, 480;\n"
			    << "\tmov.b64 %desc_a, %raw_b;\n\tmov.b64 %desc_b, %raw_c;\n"
			    << "\txor.b64 %zero_mask, %raw_a, %raw_c;\n\tcvt.u16.u64 %cta_mask, "
			       "%raw_c;\n"
			    << "\tcvt.u32.u64 %mask32, %raw_c;\n\tadd.u32 %lut, %taddr, 128;\n"
			    << "\tsetp.ne.u64 %enable, %raw_guard, 0;\n";
			for ( unsigned index = 0; index < 8; ++index )
			{
				out << "\txor.b32 %mask" << index << ", %idesc, " << index << ";\n";
			}
			if ( !value.loads )
			{
				for ( unsigned index = 0; index < value.registers; ++index )
				{
					out << "\tadd.u32 %v" << index << ", %taddr, " << index
					    << ";\n";
				}
			}
			std::string fold;
			for ( unsigned index = 0; value.loads && index < value.registers; ++index )
			{
				fold += "\txor.b32 %d, %d, %v" + std::to_string( index ) + ";\n";
			}
			for ( unsigned index = 0; index < value.metadata; ++index )
			{
				fold += "\txor.b32 %d, %d, %md" + std::to_string( index ) + ";\n";
			}
			if ( value.reduces )
			{
				fold += "\txor.b32 %d, %d, %red;\n";
			}
			write_dispatch( out, item.instruction, fold );
			write_result( out, item );
		}
	}

	std::vector<form> tcgen05_forms()
	{
		std::vector<probe> probes;
		memory_management( probes );
		data_movement( probes );
		synchronization( probes );
		weight_stationary( probes );
		plain_mma( probes );
		block_scaled_mma( probes );
		other_targets( probes );
		reduction_loads( probes );
		sm107_commits( probes );
		sm107_mma( probes );
		std::vector<form> result;
		result.reserve( probes.size() );
		for ( auto& value : probes )
		{
			auto item
			    = make_form( value.spelling, make_scalar( 'u', 32 ), value.operands );
			if ( value.operands.empty() )
			{
				item.instruction = value.spelling + ";";
			}
			item.doc_derived = true;
			item.target = value.target;
			item.target_variant = value.variant;
			item.declarations
			    = "\t.reg .b32 %taddr, %tmem_a, %meta, %scale_a, %scale_b, %idesc, "
			      "%columns, "
			      "%slot32, %barrier32, %red, %lut, %mask32;\n"
			      "\t.reg .b32 %mask<8>;\n\t.reg .b32 %md<4>;\n\t.reg .b32 %v<"
			    + std::to_string( value.registers == 0 ? 1 : value.registers )
			    + ">;\n\t.reg .b64 %desc_a, %desc_b, %zero_mask, %slot_shared, "
			      "%slot_generic, %barrier_generic;\n"
			      "\t.reg .b16 %cta_mask;\n\t.reg .pred %enable;\n"
			      "\t.shared .align 4 .b32 tmem_slot;\n\t.shared .align 8 .b64 "
			      "tmem_barrier;\n";
			item.body = [ value ]( const form& self, std::ostream& out )
			{ write_body( self, out, value ); };
			result.push_back( std::move( item ) );
		}
		return result;
	}
}
