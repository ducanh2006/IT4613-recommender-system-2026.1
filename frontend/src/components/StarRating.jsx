import React, { useState } from "react";
import Icon from "./Icon";

/**
 * Chấm điểm 1–5 sao. Hỗ trợ bàn phím, aria-pressed và trạng thái disabled.
 */
export default function StarRating({
  value = 0,
  onChange,
  disabled = false,
  size = 24,
  label = "Chấm điểm phim",
}) {
  const [hovered, setHovered] = useState(0);
  const active = hovered || value;

  return (
    <div
      className="star-rating"
      role="group"
      aria-label={label}
      onMouseLeave={() => setHovered(0)}
    >
      {[1, 2, 3, 4, 5].map((star) => {
        const isOn = active >= star;
        return (
          <button
            key={star}
            type="button"
            className={`star-btn ${isOn ? "is-on" : ""}`}
            aria-label={`${star} sao`}
            aria-pressed={value === star}
            disabled={disabled}
            onMouseEnter={() => setHovered(star)}
            onFocus={() => setHovered(star)}
            onBlur={() => setHovered(0)}
            onClick={() => onChange?.(star)}
          >
            <Icon name="star" size={size} filled={isOn} strokeWidth={1.3} />
          </button>
        );
      })}
    </div>
  );
}
