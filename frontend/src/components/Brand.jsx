import { BRAND } from "../brand.js";

export default function Brand({ large }) {
  return (
    <div className={large ? "brand large" : "brand"}>
      <img src={BRAND.logo} alt="" width={large ? 44 : 30} height={large ? 44 : 30} />
      <span>{BRAND.name}</span>
    </div>
  );
}
