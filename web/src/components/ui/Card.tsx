import { forwardRef, type HTMLAttributes, type ReactNode } from "react";

interface CardProps extends HTMLAttributes<HTMLDivElement> {
  children: ReactNode;
}

/**
 * Standard EconWatch surface container (`p-3 md:p-4`, `min-w-0` flex/grid safe).
 * Sub-sections inside a Card use `CardSection` (`border-t`) instead of nested bordered cards.
 */
export const Card = forwardRef<HTMLDivElement, CardProps>(function Card(
  { className = "", children, ...rest },
  ref,
) {
  return (
    <div
      ref={ref}
      className={`min-w-0 rounded-xl border border-slate-700/80 bg-slate-900 p-3 md:p-4 ${className}`}
      {...rest}
    >
      {children}
    </div>
  );
});

export function CardSection({
  className = "",
  children,
  ...rest
}: HTMLAttributes<HTMLDivElement>) {
  return (
    <div className={`min-w-0 border-t border-slate-800 pt-3 ${className}`} {...rest}>
      {children}
    </div>
  );
}

/**
 * Bleeds a table or full-width visual flush to the inner border of a `Card` (`294px` at `320px`, `349px` at `375px`),
 * clipping horizontal overflow without creating a horizontal scroll container.
 */
export function CardBleed({
  className = "",
  children,
  ...rest
}: HTMLAttributes<HTMLDivElement>) {
  return (
    <div className={`-mx-3 overflow-x-clip md:-mx-4 ${className}`} {...rest}>
      {children}
    </div>
  );
}
