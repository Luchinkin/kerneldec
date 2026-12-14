#include "families.hh"
#include "memory.hh"

#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

namespace kerneldec::ptx
{
	namespace
	{
		// Packed narrow elements allow any 32-bit register, unlike .f16x2
		// fragments, which require .f16x2 or .b32.
		enum class register_class : std::uint8_t
		{
			half,
			single,
			double_precision,
			bits,
			integer,
		};

		struct fragment_rule
		{
			std::uint8_t count{};
			register_class kind{};
		};

		struct matrix_form
		{
			matrix_qualifiers qualifiers;
			std::array<fragment_rule, 4> fragments{};
			// The largest sparsity selector (PTX ISA 9.7.16.6.1); a larger one is undefined.
			std::uint8_t selector_limit{};
		};

		struct requirement
		{
			isa_version version;
			unsigned architecture{};
			std::span<const std::string_view> targets{};
		};

		// "sm_120a; sm_120f from PTX 8.8".
		constexpr std::string_view geforce_targets[]{ "sm_120f" };
		// Sparse .kind::mxf4/.kind::mxf4nvf4: "sm_120a, sm_121a" only.
		constexpr std::string_view geforce_specific_targets[]{ "sm_120a", "sm_121a" };
		// ldmatrix .m16n16/.m8n16, .b8 and .src_fmt/.dst_fmt, stmatrix .m16n8/.b8:
		// "sm_100a, sm_101a, sm_120a; sm_100f, sm_101f, sm_110f, sm_120f from PTX 8.8". Only
		// the sm_120 family runs here; the other targets are accepted from the ISA text.
		constexpr std::string_view narrow_move_targets[]{
		    "sm_100f", "sm_101f", "sm_110f", "sm_120f" };
		// ldmatrix .s8.s4: "sm_90a, sm_100f, sm_110f, sm_120f" (sm_101f before PTX 9.0).
		constexpr std::string_view expanding_load_targets[]{
		    "sm_90a", "sm_100f", "sm_101f", "sm_110f", "sm_120f" };

		std::string_view type_spelling( matrix_type type )
		{
			constexpr std::string_view names[]{ ".f16", ".bf16", ".tf32", ".f32",
			    ".f64", ".e4m3", ".e5m2", ".e3m2", ".e2m3", ".e2m1", ".s8", ".u8",
			    ".s4", ".u4", ".b1", ".s32", ".b16", ".b8", ".b8x16", ".b6x16_p32",
			    ".b4x16_p64", ".ue8m0", ".ue4m3" };
			return names[ static_cast<std::size_t>( type ) ];
		}

		std::string_view layout_spelling( matrix_layout layout )
		{
			return layout == matrix_layout::row ? ".row" : ".col";
		}

		std::string_view space_spelling( memory_space space, bool cta_qualifier )
		{
			if ( space == memory_space::global )
			{
				return ".global";
			}
			if ( space == memory_space::shared )
			{
				return cta_qualifier ? ".shared::cta" : ".shared";
			}
			return "";
		}

		std::string_view rounding_spelling( matrix_rounding rounding )
		{
			constexpr std::string_view names[]{ "", ".rn", ".rz", ".rm", ".rp" };
			return names[ static_cast<std::size_t>( rounding ) ];
		}

		std::string_view bit_spelling( matrix_bit_operation operation )
		{
			constexpr std::string_view names[]{ "", ".xor.popc", ".and.popc" };
			return names[ static_cast<std::size_t>( operation ) ];
		}

		void append_shape( std::string& result, const matrix_qualifiers& value )
		{
			result += ".m";
			result += std::to_string( value.m );
			result += 'n';
			result += std::to_string( value.n );
			if ( value.k != 0 )
			{
				result += 'k';
				result += std::to_string( value.k );
			}
		}

		void append_types( std::string& result, const matrix_qualifiers& value )
		{
			for ( std::size_t index = 0; index < value.type_count; ++index )
			{
				result += type_spelling( value.types[ index ] );
			}
		}

		std::string spelling( const matrix_qualifiers& value )
		{
			std::string result;
			switch ( value.operation )
			{
			case matrix_operation::mma:
			{
				constexpr std::string_view variants[]{
				    "mma", "mma.sp", "mma.sp::ordered_metadata" };
				constexpr std::string_view kinds[]{ "", ".kind::f8f6f4",
				    ".kind::mxf4", ".kind::mxf4nvf4", ".kind::mxf8f6f4" };
				constexpr std::string_view scales[]{
				    "", ".scale_vec::1X", ".scale_vec::2X", "", ".scale_vec::4X" };
				result = variants[ static_cast<std::size_t>( value.sparsity ) ];
				result += ".sync.aligned";
				append_shape( result, value );
				result += layout_spelling( value.a_layout );
				result += layout_spelling( value.b_layout );
				result += kinds[ static_cast<std::size_t>( value.kind ) ];
				result += value.block_scale ? ".block_scale" : "";
				result += scales[ value.scale_vector ];
				result += value.satfinite ? ".satfinite" : "";
				append_types( result, value );
				result += bit_spelling( value.bit_operation );
				result += rounding_spelling( value.rounding );
				return result;
			}
			case matrix_operation::load:
			case matrix_operation::store:
				result = value.operation == matrix_operation::load ? "ldmatrix"
				                                                   : "stmatrix";
				result += ".sync.aligned";
				append_shape( result, value );
				result += ".x";
				result += std::to_string( value.matrices );
				result += value.transpose ? ".trans" : "";
				result += space_spelling( value.space, value.cta_qualifier );
				append_types( result, value );
				return result;
			case matrix_operation::transpose:
				result = "movmatrix.sync.aligned";
				append_shape( result, value );
				result += ".trans";
				append_types( result, value );
				return result;
			case matrix_operation::wmma_load:
			case matrix_operation::wmma_store:
			{
				constexpr std::string_view roles[]{ "", ".a", ".b", ".c", ".d" };
				result = value.operation == matrix_operation::wmma_load
				    ? "wmma.load"
				    : "wmma.store";
				result += roles[ static_cast<std::size_t>( value.role ) ];
				result += ".sync.aligned";
				result += layout_spelling( value.a_layout );
				append_shape( result, value );
				result += space_spelling( value.space, value.cta_qualifier );
				append_types( result, value );
				return result;
			}
			case matrix_operation::wmma_mma:
				result = "wmma.mma";
				result += bit_spelling( value.bit_operation );
				result += ".sync.aligned";
				result += layout_spelling( value.a_layout );
				result += layout_spelling( value.b_layout );
				append_shape( result, value );
				result += rounding_spelling( value.rounding );
				append_types( result, value );
				result += value.satfinite ? ".satfinite" : "";
				return result;
			}
			return result;
		}

		matrix_qualifiers shaped( matrix_operation operation, std::uint16_t m,
		    std::uint16_t n, std::uint16_t k, std::initializer_list<matrix_type> types )
		{
			matrix_qualifiers result{};
			result.operation = operation;
			result.m = m;
			result.n = n;
			result.k = k;
			for ( const auto type : types )
			{
				result.types[ result.type_count++ ] = type;
			}
			return result;
		}

		constexpr fragment_rule half( std::uint8_t count )
		{
			return { count, register_class::half };
		}

		constexpr fragment_rule single( std::uint8_t count )
		{
			return { count, register_class::single };
		}

		constexpr fragment_rule wide( std::uint8_t count )
		{
			return { count, register_class::double_precision };
		}

		constexpr fragment_rule bits( std::uint8_t count )
		{
			return { count, register_class::bits };
		}

		constexpr fragment_rule integer( std::uint8_t count )
		{
			return { count, register_class::integer };
		}

		isa_version later( isa_version left, isa_version right )
		{
			return left < right ? right : left;
		}

		class catalog
		{
		public:
			catalog()
			{
				add_mma();
				add_sparse_mma();
				add_block_scale_mma();
				add_matrix_moves();
				add_wmma_memory();
				add_wmma_mma();
				for ( std::size_t index = 0; index < forms_.size(); ++index )
				{
					index_.emplace( names_[ index ], index );
				}
				rules_.reserve( forms_.size() );
				for ( std::size_t index = 0; index < forms_.size(); ++index )
				{
					rules_.push_back( { names_[ index ], {}, {},
					    requirements_[ index ].version,
					    requirements_[ index ].architecture,
					    requirements_[ index ].targets } );
				}
			}

			[[nodiscard]] std::span<const instruction_rule> rules() const noexcept
			{
				return rules_;
			}

			[[nodiscard]] std::optional<std::size_t> find(
			    const std::string& name ) const
			{
				const auto found = index_.find( name );
				if ( found == index_.end() )
				{
					return std::nullopt;
				}
				return found->second;
			}

			[[nodiscard]] const matrix_form& form( std::size_t index ) const
			{
				return forms_[ index ];
			}

			[[nodiscard]] const instruction_rule& rule( std::size_t index ) const
			{
				return rules_[ index ];
			}

		private:
			void add( const matrix_qualifiers& qualifiers,
			    std::initializer_list<fragment_rule> fragments, requirement required,
			    std::uint8_t selector_limit = 0 )
			{
				matrix_form value{ qualifiers, {}, selector_limit };
				std::size_t index = 0;
				for ( const auto fragment : fragments )
				{
					value.fragments[ index++ ] = fragment;
				}
				// `::cta` needs PTX 7.8 (PTX ISA 9.7.16.4.3, 9.7.16.5.15).
				if ( qualifiers.cta_qualifier )
				{
					required.version = later( required.version, { 7, 8 } );
				}
				forms_.push_back( value );
				names_.push_back( spelling( qualifiers ) );
				requirements_.push_back( required );
			}

			// PTX ISA 9.7.16.5.14: dtype/ctype restrictions vary by shape.
			void add_mma()
			{
				using enum matrix_type;
				constexpr std::array layouts{
				    matrix_layout::row, matrix_layout::column };
				const auto accumulator
				    = []( matrix_type type, std::uint8_t singles )
				{ return type == f16 ? half( singles / 2 ) : single( singles ); };
				for ( const auto a_layout : layouts )
				{
					for ( const auto b_layout : layouts )
					{
						for ( const auto& [ d, c ] :
						    { std::pair{ f16, f16 }, std::pair{ f32, f16 },
						        std::pair{ f32, f32 } } )
						{
							auto value = shaped( matrix_operation::mma,
							    8, 8, 4, { d, f16, f16, c } );
							value.a_layout = a_layout;
							value.b_layout = b_layout;
							add( value,
							    { accumulator( d, 8 ), half( 2 ),
							        half( 2 ), accumulator( c, 8 ) },
							    { { 6, 4 }, 70 } );
						}
					}
				}
				const auto row_column = []( matrix_qualifiers value )
				{
					value.a_layout = matrix_layout::row;
					value.b_layout = matrix_layout::column;
					return value;
				};
				for ( const auto type : { f16, f32 } )
				{
					add( row_column( shaped( matrix_operation::mma, 16, 8, 8,
					         { type, f16, f16, type } ) ),
					    { accumulator( type, 4 ), half( 2 ), half( 1 ),
					        accumulator( type, 4 ) },
					    { { 6, 5 }, 75 } );
					add( row_column( shaped( matrix_operation::mma, 16, 8, 16,
					         { type, f16, f16, type } ) ),
					    { accumulator( type, 4 ), half( 4 ), half( 2 ),
					        accumulator( type, 4 ) },
					    { { 7, 0 }, 80 } );
				}
				struct alternate
				{
					std::uint16_t k;
					matrix_type type;
					std::uint8_t a;
					std::uint8_t b;
				};
				for ( const auto& [ k, type, a, b ] :
				    { alternate{ 4, tf32, 2, 1 }, alternate{ 8, tf32, 4, 2 },
				        alternate{ 8, bf16, 2, 1 }, alternate{ 16, bf16, 4, 2 } } )
				{
					add( row_column( shaped( matrix_operation::mma, 16, 8, k,
					         { f32, type, type, f32 } ) ),
					    { single( 4 ), bits( a ), bits( b ), single( 4 ) },
					    { { 7, 0 }, 80 } );
				}
				for ( const std::uint16_t k : { 16, 32 } )
				{
					for ( const auto a : { e4m3, e5m2 } )
					{
						for ( const auto b : { e4m3, e5m2 } )
						{
							for ( const auto type : { f16, f32 } )
							{
								const isa_version version
								    = k == 32 && type == f32
								    ? isa_version{ 8, 4 }
								    : isa_version{ 8, 7 };
								add( row_column( shaped(
								         matrix_operation::mma, 16,
								         8, k,
								         { type, a, b, type } ) ),
								    { accumulator( type, 4 ),
								        bits( k == 32 ? 4 : 2 ),
								        bits( k == 32 ? 2 : 1 ),
								        accumulator( type, 4 ) },
								    { version, 89 } );
							}
						}
					}
				}
				constexpr std::array narrow{ e4m3, e5m2, e3m2, e2m3, e2m1 };
				for ( const auto a : narrow )
				{
					for ( const auto b : narrow )
					{
						for ( const auto type : { f16, f32 } )
						{
							auto value = row_column(
							    shaped( matrix_operation::mma, 16, 8,
							        32, { type, a, b, type } ) );
							value.kind = matrix_kind::f8f6f4;
							add( value,
							    { accumulator( type, 4 ), bits( 4 ),
							        bits( 2 ), accumulator( type, 4 ) },
							    { { 8, 7 }, 120, geforce_targets } );
						}
					}
				}
				struct double_shape
				{
					std::uint16_t m;
					std::uint16_t k;
					std::uint8_t a;
					std::uint8_t b;
					std::uint8_t c;
					requirement required;
				};
				for ( const auto& [ m, k, a, b, c, required ] :
				    { double_shape{ 8, 4, 1, 1, 2, { { 7, 0 }, 80 } },
				        double_shape{ 16, 4, 2, 1, 4, { { 7, 8 }, 90 } },
				        double_shape{ 16, 8, 4, 2, 4, { { 7, 8 }, 90 } },
				        double_shape{ 16, 16, 8, 4, 4, { { 7, 8 }, 90 } } } )
				{
					for ( const auto rounding :
					    { matrix_rounding::none, matrix_rounding::nearest_even,
					        matrix_rounding::toward_zero,
					        matrix_rounding::toward_negative,
					        matrix_rounding::toward_positive } )
					{
						auto value
						    = row_column( shaped( matrix_operation::mma, m,
						        8, k, { f64, f64, f64, f64 } ) );
						value.rounding = rounding;
						add( value,
						    { wide( c ), wide( a ), wide( b ), wide( c ) },
						    required );
					}
				}
				struct integer_shape
				{
					std::uint16_t m;
					std::uint16_t k;
					std::uint8_t a;
					std::uint8_t b;
					std::uint8_t c;
					requirement required;
				};
				const auto add_integers
				    = [ & ]( std::initializer_list<integer_shape> shapes,
				          std::initializer_list<matrix_type> types )
				{
					for ( const auto& [ m, k, a, b, c, required ] : shapes )
					{
						for ( const bool saturate : { false, true } )
						{
							for ( const auto left : types )
							{
								for ( const auto right : types )
								{
									auto value
									    = row_column( shaped(
									        matrix_operation::
									            mma,
									        m, 8, k,
									        { s32, left, right,
									            s32 } ) );
									value.satfinite = saturate;
									add( value,
									    { integer( c ),
									        bits( a ),
									        bits( b ),
									        integer( c ) },
									    required );
								}
							}
						}
					}
				};
				add_integers( { { 8, 16, 1, 1, 2, { { 6, 5 }, 75 } },
				                  { 16, 16, 2, 1, 4, { { 7, 0 }, 80 } },
				                  { 16, 32, 4, 2, 4, { { 7, 0 }, 80 } } },
				    { u8, s8 } );
				add_integers( { { 8, 32, 1, 1, 2, { { 6, 5 }, 75 } },
				                  { 16, 32, 2, 1, 4, { { 7, 0 }, 80 } },
				                  { 16, 64, 4, 2, 4, { { 7, 0 }, 80 } } },
				    { u4, s4 } );
				for ( const auto& [ m, k, a, b, c, required ] :
				    { integer_shape{ 8, 128, 1, 1, 2, { { 7, 0 }, 75 } },
				        integer_shape{ 16, 128, 2, 1, 4, { { 7, 0 }, 80 } },
				        integer_shape{ 16, 256, 4, 2, 4, { { 7, 0 }, 80 } } } )
				{
					for ( const auto operation :
					    { matrix_bit_operation::exclusive_or,
					        matrix_bit_operation::conjunction } )
					{
						auto value
						    = row_column( shaped( matrix_operation::mma, m,
						        8, k, { s32, b1, b1, s32 } ) );
						value.bit_operation = operation;
						const auto conjunction = operation
						    == matrix_bit_operation::conjunction;
						add( value,
						    { integer( c ), bits( a ), bits( b ),
						        integer( c ) },
						    { conjunction ? isa_version{ 7, 1 }
						                  : required.version,
						        conjunction ? 80u
						                    : required.architecture } );
					}
				}
			}

			// PTX ISA 9.7.16.6.3 (mma.sp, mma.sp::ordered_metadata).
			void add_sparse_mma()
			{
				using enum matrix_type;
				for ( const auto sparsity :
				    { matrix_sparsity::sparse, matrix_sparsity::ordered_metadata } )
				{
					const isa_version introduced
					    = sparsity == matrix_sparsity::sparse
					    ? isa_version{ 7, 1 }
					    : isa_version{ 8, 5 };
					const auto sparse
					    = [ sparsity ]( std::uint16_t k,
					          std::initializer_list<matrix_type> types )
					{
						auto value = shaped(
						    matrix_operation::mma, 16, 8, k, types );
						value.sparsity = sparsity;
						value.a_layout = matrix_layout::row;
						value.b_layout = matrix_layout::column;
						return value;
					};
					for ( const auto& [ k, count, selector ] :
					    { std::tuple{ std::uint16_t{ 16 }, std::uint8_t{ 2 },
					          std::uint8_t{ 3 } },
					        std::tuple{ std::uint16_t{ 32 }, std::uint8_t{ 4 },
					            std::uint8_t{ 1 } } } )
					{
						add( sparse( k, { f16, f16, f16, f16 } ),
						    { half( 2 ), half( count ), half( count ),
						        half( 2 ) },
						    { introduced, 80 }, selector );
						add( sparse( k, { f32, f16, f16, f32 } ),
						    { single( 4 ), half( count ), half( count ),
						        single( 4 ) },
						    { introduced, 80 }, selector );
						add( sparse( k, { f32, bf16, bf16, f32 } ),
						    { single( 4 ), bits( count ), bits( count ),
						        single( 4 ) },
						    { introduced, 80 }, selector );
						add( sparse( k / 2, { f32, tf32, tf32, f32 } ),
						    { single( 4 ), bits( count ), bits( count ),
						        single( 4 ) },
						    { introduced, 80 }, selector );
					}
					for ( const auto a : { e4m3, e5m2 } )
					{
						for ( const auto b : { e4m3, e5m2 } )
						{
							add( sparse( 64, { f32, a, b, f32 } ),
							    { single( 4 ), bits( 4 ), bits( 4 ),
							        single( 4 ) },
							    { later( introduced, { 8, 4 } ), 89 } );
						}
					}
					for ( const auto& [ types, small_k ] :
					    { std::pair{
					          std::array{ u8, s8 }, std::uint16_t{ 32 } },
					        std::pair{
					            std::array{ u4, s4 }, std::uint16_t{ 64 } } } )
					{
						for ( const auto& [ k, count, selector ] :
						    { std::tuple{ small_k, std::uint8_t{ 2 },
						          std::uint8_t{ 1 } },
						        std::tuple{ static_cast<std::uint16_t>(
						                        small_k * 2 ),
						            std::uint8_t{ 4 },
						            std::uint8_t{ 0 } } } )
						{
							for ( const bool saturate :
							    { false, true } )
							{
								for ( const auto a : types )
								{
									for ( const auto b : types )
									{
										auto value
										    = sparse( k,
										        { s32, a, b,
										            s32 } );
										value.satfinite
										    = saturate;
										add( value,
										    { integer( 4 ),
										        bits(
										            count ),
										        bits(
										            count ),
										        integer(
										            4 ) },
										    { introduced,
										        80 },
										    selector );
									}
								}
							}
						}
					}
				}
				constexpr std::array narrow{ e4m3, e5m2, e3m2, e2m3, e2m1 };
				for ( const auto a : narrow )
				{
					for ( const auto b : narrow )
					{
						for ( const auto type : { f16, f32 } )
						{
							auto value = shaped( matrix_operation::mma,
							    16, 8, 64, { type, a, b, type } );
							value.sparsity
							    = matrix_sparsity::ordered_metadata;
							value.a_layout = matrix_layout::row;
							value.b_layout = matrix_layout::column;
							value.kind = matrix_kind::f8f6f4;
							add( value,
							    { type == f16 ? half( 2 ) : single( 4 ),
							        bits( 4 ), bits( 4 ),
							        type == f16 ? half( 2 )
							                    : single( 4 ) },
							    { { 8, 7 }, 120, geforce_targets } );
						}
					}
				}
				// The ISA lists .f16 accumulators with .e4m3/.e5m2 for sm_120, but ptxas 13.5
				// accepts them only for sm_120a/sm_120f and only with ::ordered_metadata.
				for ( const auto a : { e4m3, e5m2 } )
				{
					for ( const auto b : { e4m3, e5m2 } )
					{
						auto value = shaped( matrix_operation::mma, 16, 8,
						    64, { f16, a, b, f16 } );
						value.sparsity = matrix_sparsity::ordered_metadata;
						value.a_layout = matrix_layout::row;
						value.b_layout = matrix_layout::column;
						add( value,
						    { half( 2 ), bits( 4 ), bits( 4 ), half( 2 ) },
						    { { 8, 7 }, 120, geforce_targets } );
					}
				}
			}

			// ptxas 13.5 narrows PTX ISA Table 45 to .f32 accumulators and requires
			// sm_120a/sm_121a for sparse mxf4/mxf4nvf4. Omitted .scale_vec_size
			// means 1X for mxf8f6f4 or 2X for mxf4; mxf4nvf4 requires it.
			void add_block_scale_mma()
			{
				using enum matrix_type;
				struct scaling
				{
					matrix_kind kind;
					std::uint8_t scale_vector;
					matrix_type scale_type;
					isa_version version;
				};
				for ( const auto sparsity :
				    { matrix_sparsity::dense, matrix_sparsity::ordered_metadata } )
				{
					const bool sparse
					    = sparsity == matrix_sparsity::ordered_metadata;
					const auto block
					    = [ & ]( const scaling& scale, std::uint16_t k,
					          matrix_type a, matrix_type b,
					          std::span<const std::string_view> targets )
					{
						auto value = shaped( matrix_operation::mma, 16, 8,
						    k, { f32, a, b, f32, scale.scale_type } );
						value.sparsity = sparsity;
						value.a_layout = matrix_layout::row;
						value.b_layout = matrix_layout::column;
						value.kind = scale.kind;
						value.block_scale = true;
						value.scale_vector = scale.scale_vector;
						add( value,
						    { single( 4 ), bits( 4 ),
						        bits( sparse ? 4 : 2 ), single( 4 ) },
						    { scale.version, 120, targets } );
					};
					constexpr std::array narrow{ e4m3, e5m2, e3m2, e2m3, e2m1 };
					for ( const std::uint8_t scale_vector : { 0, 1 } )
					{
						for ( const auto a : narrow )
						{
							for ( const auto b : narrow )
							{
								block( { matrix_kind::mxf8f6f4,
								           scale_vector, ue8m0,
								           { 8, 7 } },
								    sparse ? 64 : 32, a, b,
								    geforce_targets );
							}
						}
					}
					const std::span<const std::string_view> fp4_targets = sparse
					    ? std::span<const std::string_view>(
					          geforce_specific_targets )
					    : std::span<const std::string_view>( geforce_targets );
					for ( const auto& scale :
					    { scaling{ matrix_kind::mxf4, 0, ue8m0, { 8, 7 } },
					        scaling{ matrix_kind::mxf4, 2, ue8m0, { 8, 7 } },
					        scaling{
					            matrix_kind::mxf4nvf4, 2, ue8m0, { 8, 7 } },
					        scaling{
					            matrix_kind::mxf4nvf4, 4, ue8m0, { 9, 1 } },
					        scaling{
					            matrix_kind::mxf4nvf4, 4, ue4m3, { 8, 7 } } } )
					{
						block( scale, sparse ? 128 : 64, e2m1, e2m1,
						    fp4_targets );
					}
				}
			}

			// PTX ISA 9.7.16.5.15-17 (ldmatrix, stmatrix, movmatrix).
			void add_matrix_moves()
			{
				using enum matrix_type;
				struct space
				{
					memory_space value;
					bool cta;
				};
				constexpr std::array spaces{ space{ memory_space::generic, false },
				    space{ memory_space::shared, false },
				    space{ memory_space::shared, true } };
				const auto move
				    = [ & ]( matrix_operation operation, std::uint16_t m,
				          std::uint16_t n, std::uint8_t matrices, bool transpose,
				          std::initializer_list<matrix_type> types,
				          std::uint8_t registers, requirement required )
				{
					for ( const auto& [ value, cta ] : spaces )
					{
						auto qualifiers
						    = shaped( operation, m, n, 0, types );
						qualifiers.matrices = matrices;
						qualifiers.transpose = transpose;
						qualifiers.space = value;
						qualifiers.cta_qualifier = cta;
						add( qualifiers, { bits( registers ) }, required );
					}
				};
				for ( const std::uint8_t matrices : { 1, 2, 4 } )
				{
					for ( const bool transpose : { false, true } )
					{
						move( matrix_operation::load, 8, 8, matrices,
						    transpose, { b16 }, matrices,
						    { { 6, 5 }, 75 } );
						move( matrix_operation::store, 8, 8, matrices,
						    transpose, { b16 }, matrices,
						    { { 7, 8 }, 90 } );
					}
				}
				add( shaped( matrix_operation::transpose, 8, 8, 0, { b16 } ),
				    { bits( 1 ), bits( 1 ) }, { { 7, 8 }, 75 } );
				// .m16n16 needs .trans and .x1/.x2; .m8n16 rejects .trans; stmatrix .m16n8
				// needs .trans (ptxas 13.5 enforces each).
				const auto formats
				    = [ & ]( std::uint16_t m, std::uint16_t n,
				          std::uint8_t matrices, std::uint8_t registers )
				{
					const requirement required{
					    { 8, 6 }, 100, narrow_move_targets };
					const bool transpose = m == 16;
					move( matrix_operation::load, m, n, matrices, transpose,
					    { b8x16, b6x16_p32 }, registers, required );
					move( matrix_operation::load, m, n, matrices, transpose,
					    { b8x16, b4x16_p64 }, registers, required );
				};
				for ( const std::uint8_t matrices : { 1, 2 } )
				{
					const auto registers
					    = static_cast<std::uint8_t>( 2 * matrices );
					move( matrix_operation::load, 16, 16, matrices, true,
					    { b8 }, registers,
					    { { 8, 6 }, 100, narrow_move_targets } );
					formats( 16, 16, matrices, registers );
				}
				for ( const std::uint8_t matrices : { 1, 2, 4 } )
				{
					formats( 8, 16, matrices, matrices );
					move( matrix_operation::load, 8, 16, matrices, false,
					    { s8, s4 }, matrices,
					    { { 9, 4 }, 90, expanding_load_targets } );
					move( matrix_operation::store, 16, 8, matrices, true,
					    { b8 }, matrices,
					    { { 8, 6 }, 100, narrow_move_targets } );
				}
			}

			struct wmma_shape
			{
				std::uint16_t m;
				std::uint16_t n;
				std::uint16_t k;
			};

			static requirement shape_requirement(
			    const wmma_shape& shape, isa_version version, unsigned architecture )
			{
				// .m8n32k16 and .m32n8k16 need PTX 6.1 (PTX ISA 9.7.16.4.3).
				if ( shape.m != shape.n && version < isa_version{ 6, 1 } )
				{
					version = { 6, 1 };
				}
				return { version, architecture };
			}

			void add_wmma_access( matrix_operation operation, matrix_role role,
			    const wmma_shape& shape, matrix_type type,
			    std::span<const matrix_layout> layouts, fragment_rule fragment,
			    requirement required )
			{
				struct space
				{
					memory_space value;
					bool cta;
				};
				constexpr std::array spaces{ space{ memory_space::generic, false },
				    space{ memory_space::global, false },
				    space{ memory_space::shared, false },
				    space{ memory_space::shared, true } };
				for ( const auto layout : layouts )
				{
					for ( const auto& [ value, cta ] : spaces )
					{
						auto qualifiers = shaped( operation, shape.m,
						    shape.n, shape.k, { type } );
						qualifiers.role = role;
						qualifiers.a_layout = layout;
						qualifiers.space = value;
						qualifiers.cta_qualifier = cta;
						add( qualifiers, { fragment }, required );
					}
				}
			}

			// PTX ISA 9.7.16.4.1-4 (fragments, wmma.load, wmma.store).
			void add_wmma_memory()
			{
				using enum matrix_type;
				constexpr std::array both{
				    matrix_layout::row, matrix_layout::column };
				constexpr std::array row{ matrix_layout::row };
				constexpr std::array column{ matrix_layout::column };
				constexpr std::array shapes{ wmma_shape{ 16, 16, 16 },
				    wmma_shape{ 8, 32, 16 }, wmma_shape{ 32, 8, 16 } };
				struct multiplicand
				{
					matrix_type type;
					std::uint8_t a[ 3 ];
					std::uint8_t b[ 3 ];
					register_class kind;
					isa_version version;
					unsigned architecture;
				};
				for ( const auto& [ type, a, b, kind, version, architecture ] :
				    { multiplicand{ f16, { 8, 8, 8 }, { 8, 8, 8 },
				          register_class::half, { 6, 0 }, 70 },
				        multiplicand{ s8, { 2, 1, 4 }, { 2, 4, 1 },
				            register_class::bits, { 6, 3 }, 72 },
				        multiplicand{ u8, { 2, 1, 4 }, { 2, 4, 1 },
				            register_class::bits, { 6, 3 }, 72 },
				        multiplicand{ bf16, { 4, 2, 8 }, { 4, 8, 2 },
				            register_class::bits, { 7, 0 }, 80 } } )
				{
					for ( std::size_t index = 0; index < shapes.size();
					    ++index )
					{
						const auto required = shape_requirement(
						    shapes[ index ], version, architecture );
						add_wmma_access( matrix_operation::wmma_load,
						    matrix_role::a, shapes[ index ], type, both,
						    { a[ index ], kind }, required );
						add_wmma_access( matrix_operation::wmma_load,
						    matrix_role::b, shapes[ index ], type, both,
						    { b[ index ], kind }, required );
					}
				}
				for ( const auto role : { matrix_role::a, matrix_role::b } )
				{
					add_wmma_access( matrix_operation::wmma_load, role,
					    { 16, 16, 8 }, tf32, both, bits( 4 ),
					    { { 7, 0 }, 80 } );
					add_wmma_access( matrix_operation::wmma_load, role,
					    { 8, 8, 4 }, f64, both, wide( 1 ), { { 7, 0 }, 80 } );
					for ( const auto& [ shape, types ] :
					    { std::pair{
					          wmma_shape{ 8, 8, 32 }, std::array{ s4, u4 } },
					        std::pair{ wmma_shape{ 8, 8, 128 },
					            std::array{ b1, b1 } } } )
					{
						for ( std::size_t index = 0;
						    index < ( types[ 0 ] == b1 ? 1u : 2u );
						    ++index )
						{
							add_wmma_access(
							    matrix_operation::wmma_load, role,
							    shape, types[ index ],
							    role == matrix_role::a ? row : column,
							    bits( 1 ), { { 6, 3 }, 75 } );
						}
					}
				}
				for ( const auto operation :
				    { matrix_operation::wmma_load, matrix_operation::wmma_store } )
				{
					const auto role = operation == matrix_operation::wmma_load
					    ? matrix_role::c
					    : matrix_role::d;
					for ( const auto& shape : shapes )
					{
						add_wmma_access( operation, role, shape, f16, both,
						    half( 4 ),
						    shape_requirement( shape, { 6, 0 }, 70 ) );
						add_wmma_access( operation, role, shape, f32, both,
						    single( 8 ),
						    shape_requirement( shape, { 6, 0 }, 70 ) );
						add_wmma_access( operation, role, shape, s32, both,
						    integer( 8 ),
						    shape_requirement( shape, { 6, 3 }, 72 ) );
					}
					add_wmma_access( operation, role, { 16, 16, 8 }, f32, both,
					    single( 8 ), { { 7, 0 }, 80 } );
					add_wmma_access( operation, role, { 8, 8, 4 }, f64, both,
					    wide( 2 ), { { 7, 0 }, 80 } );
					add_wmma_access( operation, role, { 8, 8, 32 }, s32, both,
					    integer( 2 ), { { 6, 3 }, 75 } );
					add_wmma_access( operation, role, { 8, 8, 128 }, s32, both,
					    integer( 2 ), { { 6, 3 }, 75 } );
				}
			}

			// PTX ISA 9.7.16.4.5 (wmma.mma); .satfinite on floating-point wmma.mma was removed
			// in PTX 6.5.
			void add_wmma_mma()
			{
				using enum matrix_type;
				constexpr std::array layouts{
				    matrix_layout::row, matrix_layout::column };
				constexpr std::array shapes{ wmma_shape{ 16, 16, 16 },
				    wmma_shape{ 8, 32, 16 }, wmma_shape{ 32, 8, 16 } };
				const auto mma = []( const wmma_shape& shape,
				                     matrix_layout a_layout, matrix_layout b_layout,
				                     std::initializer_list<matrix_type> types )
				{
					auto value = shaped( matrix_operation::wmma_mma, shape.m,
					    shape.n, shape.k, types );
					value.a_layout = a_layout;
					value.b_layout = b_layout;
					return value;
				};
				const auto accumulator = []( matrix_type type )
				{ return type == f16 ? half( 4 ) : single( 8 ); };
				constexpr std::uint8_t integer_a[]{ 2, 1, 4 };
				constexpr std::uint8_t integer_b[]{ 2, 4, 1 };
				constexpr std::uint8_t brain_a[]{ 4, 2, 8 };
				constexpr std::uint8_t brain_b[]{ 4, 8, 2 };
				for ( const auto a_layout : layouts )
				{
					for ( const auto b_layout : layouts )
					{
						for ( std::size_t index = 0; index < shapes.size();
						    ++index )
						{
							const auto& shape = shapes[ index ];
							for ( const auto d : { f16, f32 } )
							{
								for ( const auto c : { f16, f32 } )
								{
									add( mma( shape, a_layout,
									         b_layout,
									         { d, c } ),
									    { accumulator( d ),
									        half( 8 ),
									        half( 8 ),
									        accumulator( c ) },
									    shape_requirement(
									        shape, { 6, 0 },
									        70 ) );
								}
							}
							for ( const auto type : { s8, u8 } )
							{
								for ( const bool saturate :
								    { false, true } )
								{
									auto value = mma( shape,
									    a_layout, b_layout,
									    { s32, type, type,
									        s32 } );
									value.satfinite = saturate;
									add( value,
									    { integer( 8 ),
									        bits( integer_a
									                [ index ] ),
									        bits( integer_b
									                [ index ] ),
									        integer( 8 ) },
									    shape_requirement(
									        shape, { 6, 3 },
									        72 ) );
								}
							}
							add( mma( shape, a_layout, b_layout,
							         { f32, bf16, bf16, f32 } ),
							    { single( 8 ), bits( brain_a[ index ] ),
							        bits( brain_b[ index ] ),
							        single( 8 ) },
							    { { 7, 0 }, 80 } );
						}
						add( mma( { 16, 16, 8 }, a_layout, b_layout,
						         { f32, tf32, tf32, f32 } ),
						    { single( 8 ), bits( 4 ), bits( 4 ),
						        single( 8 ) },
						    { { 7, 0 }, 80 } );
						for ( const auto rounding : { matrix_rounding::none,
						          matrix_rounding::nearest_even,
						          matrix_rounding::toward_zero,
						          matrix_rounding::toward_negative,
						          matrix_rounding::toward_positive } )
						{
							auto value = mma( { 8, 8, 4 }, a_layout,
							    b_layout, { f64, f64, f64, f64 } );
							value.rounding = rounding;
							add( value,
							    { wide( 2 ), wide( 1 ), wide( 1 ),
							        wide( 2 ) },
							    { { 7, 0 }, 80 } );
						}
					}
				}
				for ( const auto type : { s4, u4 } )
				{
					for ( const bool saturate : { false, true } )
					{
						auto value = mma( { 8, 8, 32 }, matrix_layout::row,
						    matrix_layout::column,
						    { s32, type, type, s32 } );
						value.satfinite = saturate;
						add( value,
						    { integer( 2 ), bits( 1 ), bits( 1 ),
						        integer( 2 ) },
						    { { 6, 3 }, 75 } );
					}
				}
				for ( const auto operation : { matrix_bit_operation::exclusive_or,
				          matrix_bit_operation::conjunction } )
				{
					auto value = mma( { 8, 8, 128 }, matrix_layout::row,
					    matrix_layout::column, { s32, b1, b1, s32 } );
					value.bit_operation = operation;
					const bool conjunction
					    = operation == matrix_bit_operation::conjunction;
					add( value,
					    { integer( 2 ), bits( 1 ), bits( 1 ), integer( 2 ) },
					    { conjunction ? isa_version{ 7, 1 }
					                  : isa_version{ 6, 3 },
					        conjunction ? 80u : 75u } );
				}
			}

			std::vector<matrix_form> forms_;
			std::vector<std::string> names_;
			std::vector<requirement> requirements_;
			std::vector<instruction_rule> rules_;
			std::unordered_map<std::string_view, std::size_t> index_;
		};

		const catalog& matrix_catalog()
		{
			static const catalog value;
			return value;
		}

		constexpr instruction_rule unknown_rule{ "matrix instruction", {}, {} };

		scalar_type register_type( register_class kind )
		{
			switch ( kind )
			{
			case register_class::half:
				return { type_class::half_pair, 32 };
			case register_class::single:
				return { type_class::floating_point, 32 };
			case register_class::double_precision:
				return { type_class::floating_point, 64 };
			case register_class::bits:
				return { type_class::bit, 32 };
			case register_class::integer:
				return { type_class::signed_integer, 32 };
			}
			return {};
		}

		bool writes_first_fragment( matrix_operation operation )
		{
			return operation != matrix_operation::store
			    && operation != matrix_operation::wmma_store;
		}

		class tensor_lowering
		{
		public:
			tensor_lowering( lift_context& context, const matrix_instruction& operation,
			    std::string name )
			    : context_( context )
			    , operation_( operation )
			    , name_( std::move( name ) )
			{
			}

			check_result fragment( std::size_t index, const fragment_rule& rule )
			{
				const auto& fragment = operation_.fragments[ index ];
				if ( fragment.count != rule.count )
				{
					return lift_context::failure( fragment.span,
					    "'" + name_ + "' expects "
					        + std::to_string( rule.count )
					        + ( rule.count == 1 ? " register" : " registers" )
					        + " in this fragment" );
				}
				const auto output = index == 0
				    && writes_first_fragment( operation_.qualifiers.operation );
				const auto expected = register_type( rule.kind );
				for ( std::size_t element = 0; element < fragment.count; ++element )
				{
					const auto& reg
					    = operation_.registers[ fragment.first + element ];
					if ( auto checked = context_.check_register(
					         reg, operand_role::exact, expected );
					    !checked )
					{
						return checked;
					}
					const auto type = width_of( expected.bits );
					result_.operands.push_back( output
					        ? ir::matrix_operand{ ir::matrix_operand_kind::
					                                  output,
					              type, reg.id.index }
					        : ir::matrix_operand{
					              ir::matrix_operand_kind::input, type,
					              context_.read_register( reg.id ).index } );
				}
				result_.groups.push_back(
				    { operation_.qualifiers.operation == matrix_operation::transpose
				            ? ir::matrix_group_kind::scalar
				            : ir::matrix_group_kind::vector,
				        fragment.count } );
				return {};
			}

			check_result address()
			{
				const auto& address = operation_.address;
				const auto space = operation_.qualifiers.space;
				if ( !window_space( space ) )
				{
					if ( auto checked = context_.check_operand( address,
					         operand_role::address,
					         { type_class::unsigned_integer, 64 } );
					    !checked )
					{
						return checked;
					}
				}
				const auto value = read_memory_address( context_, address, space );
				if ( !value )
				{
					return std::unexpected( value.error() );
				}
				result_.operands.push_back( { ir::matrix_operand_kind::input,
				    ir::width::b64, value->index } );
				result_.groups.push_back( { ir::matrix_group_kind::address, 1 } );
				return {};
			}

			// A register or literal integer read as `bits`; literals stay in the text.
			check_result scalar(
			    const operand& value, unsigned bits, bool literal_only = false )
			{
				const scalar_type expected{ type_class::unsigned_integer,
				    static_cast<std::uint8_t>( bits ) };
				if ( const auto* literal = std::get_if<immediate>( &value.value ) )
				{
					if ( literal->kind != literal_kind::integer )
					{
						return lift_context::failure(
						    value.span, "expected an integer operand" );
					}
					result_.operands.push_back(
					    { ir::matrix_operand_kind::immediate, width_of( bits ),
					        literal->value
					            & ( bits == 64 ? ~std::uint64_t{}
					                           : ( std::uint64_t{ 1 } << bits )
					                        - 1 ) } );
					return {};
				}
				if ( literal_only )
				{
					return lift_context::failure(
					    value.span, "expected an integer constant" );
				}
				if ( auto checked = context_.check_operand(
				         value, operand_role::exact, expected );
				    !checked )
				{
					return checked;
				}
				result_.operands.push_back(
				    { ir::matrix_operand_kind::input, width_of( bits ),
				        context_.read_operand( value, bits ).index } );
				return {};
			}

			void group( ir::matrix_group_kind kind, std::uint8_t count )
			{
				result_.groups.push_back( { kind, count } );
			}

			ir::tensor_instruction take( bool memory )
			{
				result_.opcode = std::move( name_ );
				result_.memory = memory;
				return std::move( result_ );
			}

			[[nodiscard]] const std::string& name() const noexcept
			{
				return name_;
			}

			// PTX ISA 9.7.16.3: each .b32 scale is followed by {byte-id, thread-id}.
			// ptxas enforces Table 46 ranges for immediate selectors.
			check_result block_scale(
			    std::span<const operand> values, const matrix_qualifiers& qualifiers )
			{
				auto scale_vector = qualifiers.scale_vector;
				if ( scale_vector == 0 )
				{
					scale_vector
					    = qualifiers.kind == matrix_kind::mxf8f6f4 ? 1 : 2;
				}
				for ( std::size_t side = 0; side < 2; ++side )
				{
					const auto& data = values[ 3 * side ];
					if ( !std::holds_alternative<register_id>( data.value ) )
					{
						return lift_context::failure(
						    data.span, "expected a 32-bit scale register" );
					}
					if ( auto checked = scalar( data, 32 ); !checked )
					{
						return checked;
					}
					group( ir::matrix_group_kind::scalar, 1 );
					const auto byte_step = scale_vector == 2 ? 2u : 1u;
					const auto byte_limit = scale_vector == 4 ? 0u : 3u;
					if ( auto checked
					    = selector( values[ 3 * side + 1 ], byte_limit,
					        byte_step, side == 0 ? "byte-id-a" : "byte-id-b" );
					    !checked )
					{
						return checked;
					}
					if ( auto checked
					    = selector( values[ 3 * side + 2 ], side == 0 ? 1u : 3u,
					        1, side == 0 ? "thread-id-a" : "thread-id-b" );
					    !checked )
					{
						return checked;
					}
					group( ir::matrix_group_kind::vector, 2 );
				}
				return {};
			}

			check_result selector( const operand& value, unsigned limit, unsigned step,
			    std::string_view role )
			{
				const auto* literal = std::get_if<immediate>( &value.value );
				if ( literal != nullptr && literal->kind == literal_kind::integer
				    && ( literal->value > limit || literal->value % step != 0 ) )
				{
					std::string allowed;
					for ( unsigned candidate = 0; candidate <= limit;
					    candidate += step )
					{
						allowed += allowed.empty() ? "" : ", ";
						allowed += std::to_string( candidate );
					}
					return lift_context::failure( value.span,
					    "'" + name_ + "' requires " + std::string( role )
					        + " in {" + allowed + "}" );
				}
				return scalar( value, 16 );
			}

		private:
			lift_context& context_;
			const matrix_instruction& operation_;
			std::string name_;
			ir::tensor_instruction result_;
		};
	}

	std::span<const instruction_rule> tensor_rules()
	{
		return matrix_catalog().rules();
	}

	instruction_view describe( const matrix_instruction& value )
	{
		const auto& table = matrix_catalog();
		const auto index = table.find( spelling( value.qualifiers ) );
		return { index ? &table.rule( *index ) : &unknown_rule, {}, 0, {} };
	}

	lower_result lower( lift_context& context, const matrix_instruction& operation )
	{
		const auto& table = matrix_catalog();
		auto name = spelling( operation.qualifiers );
		const auto index = table.find( name );
		if ( !index )
		{
			return lift_context::failure( operation.modifier_span,
			    "unsupported tensor-core instruction '" + name + "'" );
		}
		const auto& form = table.form( *index );
		const auto& qualifiers = operation.qualifiers;
		tensor_lowering lowering( context, operation, std::move( name ) );
		const auto fragment = [ & ]( std::size_t which )
		{ return lowering.fragment( which, form.fragments[ which ] ); };
		check_result checked;
		bool memory = false;
		switch ( qualifiers.operation )
		{
		case matrix_operation::mma:
		case matrix_operation::wmma_mma:
		{
			for ( std::size_t which = 0; which < 4 && checked; ++which )
			{
				checked = fragment( which );
			}
			if ( !checked )
			{
				break;
			}
			std::size_t next = 0;
			if ( qualifiers.sparsity != matrix_sparsity::dense )
			{
				checked = lowering.scalar( operation.scalars[ 0 ], 32 );
				if ( !checked )
				{
					break;
				}
				lowering.group( ir::matrix_group_kind::scalar, 1 );
				const auto& selector = operation.scalars[ 1 ];
				const auto* literal = std::get_if<immediate>( &selector.value );
				if ( literal == nullptr || literal->kind != literal_kind::integer
				    || literal->value > form.selector_limit )
				{
					return lift_context::failure( selector.span,
					    "'" + lowering.name()
					        + "' requires a sparsity selector in the range 0.."
					        + std::to_string( form.selector_limit ) );
				}
				checked = lowering.scalar( selector, 32, true );
				lowering.group( ir::matrix_group_kind::scalar, 1 );
				next = 2;
			}
			if ( checked && qualifiers.block_scale )
			{
				checked = lowering.block_scale(
				    std::span( operation.scalars ).subspan( next ), qualifiers );
			}
			break;
		}
		case matrix_operation::load:
		case matrix_operation::wmma_load:
			memory = true;
			checked = fragment( 0 );
			if ( checked )
			{
				checked = lowering.address();
			}
			break;
		case matrix_operation::store:
		case matrix_operation::wmma_store:
			memory = true;
			checked = lowering.address();
			if ( checked )
			{
				checked = fragment( 0 );
			}
			break;
		case matrix_operation::transpose:
			checked = fragment( 0 );
			if ( checked )
			{
				checked = fragment( 1 );
			}
			break;
		}
		if ( checked && !operation.scalars.empty()
		    && ( qualifiers.operation == matrix_operation::wmma_load
		        || qualifiers.operation == matrix_operation::wmma_store ) )
		{
			checked = lowering.scalar( operation.scalars[ 0 ], 32 );
			lowering.group( ir::matrix_group_kind::scalar, 1 );
		}
		if ( !checked )
		{
			return std::unexpected( checked.error() );
		}
		return lowering.take( memory );
	}
}
