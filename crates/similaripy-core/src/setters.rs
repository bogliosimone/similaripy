/// Chained setters, one per listed field of an options struct:
/// `Options::cosine().k(50)`. A field after `opt` is an `Option<T>` and its
/// setter takes the `T`; holding an `Option`, set the field itself. After
/// `into`, the same with an `impl Into<T>`: any slice, array or `Vec` it takes.
macro_rules! setters {
    ($name:ident $(<$lt:lifetime>)? { $($f:ident: $t:ty),* $(,)? } $(opt { $($of:ident: $ot:ty),* $(,)? })? $(into { $($if:ident: $it:ty),* $(,)? })?) => {
        #[allow(clippy::should_implement_trait)] // `ViewUpdate::add`: Python's name
        impl $(<$lt>)? $name $(<$lt>)? {
            $(
                #[doc = concat!("Sets [`", stringify!($f), "`](field@Self::", stringify!($f), ").")]
                #[must_use]
                pub fn $f(mut self, $f: $t) -> Self {
                    self.$f = $f;
                    self
                }
            )*
            $($(
                #[doc = concat!("Sets [`", stringify!($of), "`](field@Self::", stringify!($of), ").")]
                #[must_use]
                pub fn $of(mut self, $of: $ot) -> Self {
                    self.$of = Some($of);
                    self
                }
            )*)?
            $($(
                #[doc = concat!("Sets [`", stringify!($if), "`](field@Self::", stringify!($if), ").")]
                #[must_use]
                pub fn $if(mut self, $if: impl Into<$it>) -> Self {
                    self.$if = Some($if.into());
                    self
                }
            )*)?
        }
    };
}
pub(crate) use setters;
