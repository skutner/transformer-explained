// Global engine settings.
//
// Every tensor stores its numbers in one flat typed array. Float32Array is the
// default (it is what browsers train with). Gradient checks switch to
// Float64Array, because finite differences need more digits than float32 has.

export const config = {
  ArrayType: Float32Array,
};

/** Choose the typed array used by every tensor created from now on. */
export function setArrayType(ArrayType) {
  if (ArrayType !== Float32Array && ArrayType !== Float64Array) {
    throw new Error('setArrayType: use Float32Array or Float64Array');
  }
  config.ArrayType = ArrayType;
}

export function getArrayType() {
  return config.ArrayType;
}
