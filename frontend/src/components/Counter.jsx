import { useEffect, useState } from "react";
import { animate } from "framer-motion";

export default function Counter({ value, suffix = "", decimals = 0 }) {
  const [v, setV] = useState(0);
  useEffect(() => {
    const c = animate(0, value, { duration: 1.1, ease: "easeOut", onUpdate: setV });
    return () => c.stop();
  }, [value]);
  return <>{v.toFixed(decimals)}{suffix}</>;
}
