import { Backend } from "./backend";
import { dtype, dtypeHiearchy, MemoryBuffer, TypedArray } from "./dtype";
import { erf, erfc, erfinv, fyShuffle, randInt, randNormal, randUniform } from "./utils";

export type Callable = ((input: Tensor) => Tensor) | { forward: (input: Tensor) => Tensor }

export type TensorValue = number | ArrayLike<TensorValue>;

export interface TensorOptions {
    shape?: number[];
    strides?: number[];
    offset?: number;
    numel?: number;
    grad?: Tensor;
    requiresGrad?: boolean;
    gradFn?: Function;
    children?: Tensor[];
    device?: string;
    dtype?: dtype;
}

export class Tensor {
    public value: MemoryBuffer;
    public shape: number[];
    public strides: number[];
    public offset: number;
    public numel: number;
    public grad?: Tensor;
    public requiresGrad: boolean;
    public gradFn: Function;
    public children: Tensor[];
    public device: string;
    public dtype: dtype;
    static training: boolean = false;
    static noGrad: boolean = false;
    static createGraph: boolean = false;

    constructor(value: TensorValue, options: TensorOptions = {}) {
        // Memory buffer
        this.dtype = options.dtype ?? "float32";
        const flatValue = Tensor.flattenValue(value);
        const TypedArrayConstructor = TypedArray[this.dtype];
        this.value = flatValue instanceof TypedArrayConstructor ? flatValue : TypedArrayConstructor.from(flatValue);

        // Tensor metadata
        this.shape = options.shape ?? Tensor.getShape(value);
        this.strides = options.strides ?? Tensor.getStrides(this.shape);
        this.offset = options.offset ?? 0;
        this.numel = options.numel ?? Tensor.shapeToSize(this.shape);
        this.device = options.device ?? "cpu";

        // Autograd data
        this.grad = options.grad;
        this.requiresGrad = options.requiresGrad ?? false;
        this.gradFn = options.gradFn ?? (() => { });
        this.children = options.children ?? [];

        // Move to device in-place
        this.to_(this.device);
    }

    // Utility to flatten an nD array to be 1D
    static flattenValue(tensorValue: TensorValue): ArrayLike<number> {
        // Handle scalar tensors
        if (typeof tensorValue === "number") return [tensorValue];
        // If value is already 1D, we just need to return the value ('s reference)
        if (typeof tensorValue[0] === "number") return tensorValue as ArrayLike<number>;

        // Or else recursively traverse through the nD array to flatten
        const result: number[] = [];

        function traverse(arr: TensorValue) {
            if (typeof arr === "number") {
                result.push(arr);
                // Assume if we can index a value, it is an ArrayLike
            } else if (typeof arr[0] !== "undefined") {
                for (let index = 0; index < arr.length; index++) {
                    traverse(arr[index]);
                }
            }
        }

        traverse(tensorValue);

        return result;
    }

    // Utility to get shape from tensor *value*
    static getShape(tensorValue: TensorValue): number[] {
        const shape: number[] = [];

        let subA = tensorValue;

        while (typeof subA !== "number" && typeof subA !== "undefined") {
            shape.push(subA.length);
            subA = subA[0];
        }

        return shape;
    }

    // Utility to get strides from shape
    static getStrides(shape: number[]): number[] {
        if (shape.length === 0) return [];

        const strides: number[] = new Array(shape.length);

        strides[strides.length - 1] = 1;

        for (let i = strides.length - 2; i >= 0; i--) {
            strides[i] = strides[i + 1] * shape[i + 1];
        }

        return strides;
    }

    // Left-pad shape and strides for two shape to be of same length
    static padShape(
        stridesA: number[],
        stridesB: number[],
        shapeA: number[],
        shapeB: number[]
    ): [
            number[],
            number[],
            number[],
            number[]
        ] {
        const newStrideA = [...stridesA], newStrideB = [...stridesB];
        const newShapeA = [...shapeA], newShapeB = [...shapeB];

        while (newStrideA.length < newStrideB.length) {
            const newStride = newShapeA[0] * newStrideA[0];
            newStrideA.unshift(newStride);
            newShapeA.unshift(1);
        }

        while (newStrideA.length > newStrideB.length) {
            const newStride = newShapeB[0] * newStrideB[0];
            newStrideB.unshift(newStride);
            newShapeB.unshift(1);
        }

        return [newStrideA, newStrideB, newShapeA, newShapeB];
    }

    // Broadcast shapes
    static broadcastShapes(shapeA: number[], shapeB: number[]): number[] {
        const newShape = new Array(shapeA.length);

        for (let index = 0; index < shapeA.length; index++) {
            if (shapeA[index] === 1) {
                newShape[index] = shapeB[index];
            } else if (shapeB[index] === 1) {
                newShape[index] = shapeA[index]
            } else if (shapeA[index] === shapeB[index]) {
                newShape[index] = shapeA[index]
            } else {
                throw new Error(`Can not broadcast shapes: ${shapeA} and ${shapeB}`);
            }
        }

        return newShape;
    }

    // Utility to list, for every position of a tensor in row-major order, where its element sits in the buffer.
    // Walks the innermost dim in a tight loop and the outer dims like an odometer, so nothing is allocated per element
    static stridedIndices(shape: number[], strides: number[], offset: number): Int32Array {
        const size = Tensor.shapeToSize(shape);
        const indices = new Int32Array(size);

        if (size === 0) return indices;
        if (shape.length === 0) {
            indices[0] = offset;
            return indices;
        }

        const lastDim = shape.length - 1;
        const innerSize = shape[lastDim];
        const innerStride = strides[lastDim];
        const outerCoords = new Array(lastDim).fill(0);
        let base = offset;

        for (let start = 0; start < size; start += innerSize) {
            for (let j = 0; j < innerSize; j++) {
                indices[start + j] = base + j * innerStride;
            }

            // Advance the outer dims by one position
            for (let dim = lastDim - 1; dim >= 0; dim--) {
                outerCoords[dim]++;
                base += strides[dim];

                if (outerCoords[dim] < shape[dim]) break;

                base -= strides[dim] * shape[dim];
                outerCoords[dim] = 0;
            }
        }

        return indices;
    }

    // Utility to convert flat index to array of coordinates
    static indexToCoords(index: number, strides: number[]): number[] {
        const coords = new Array(strides.length);
        let remaining = index;

        for (let dim = 0; dim < strides.length; dim++) {
            coords[dim] = Math.floor(remaining / strides[dim]);
            remaining %= strides[dim];
        }

        return coords;
    }

    // Utility to convert array of coordinates to *unbroadcasted* flat index 
    static coordsToUnbroadcastedIndex(coords: number[], shape: number[], strides: number[]): number {
        let index = 0;

        for (let i = 0; i < coords.length; i++) {
            // Handle broadcasting
            const actualCoord = shape[i] === 1 ? 0 : coords[i];
            index += actualCoord * strides[i];
        }

        return index;
    }

    // Utility to convert array of coordinates to flat index 
    static coordsToIndex(coords: number[], strides: number[]): number {
        let index = 0;

        for (let i = 0; i < coords.length; i++) {
            index += coords[i] * strides[i];
        }

        return index;
    }

    // Utility to convert shape into 1D value array size
    static shapeToSize(shape: number[]): number {
        let prod = 1;

        for (let i = 0; i < shape.length; i++) {
            prod *= shape[i];
        }

        return prod;
    }

    // Utility to get best possible result type if type conflicts happen:
    static getResultDtype(type1: dtype, type2: dtype): dtype {
        if (type1 === type2) return type1;

        const type1Ranking = dtypeHiearchy[type1];
        const type2Ranking = dtypeHiearchy[type2];

        if (type1Ranking > type2Ranking) {
            return type1;
        }

        return type2;
    }

    // Utility to handle other tensor if an op needs other operands
    handleOther(other: Tensor | TensorValue, forceSameDevice = true): Tensor {
        if (other instanceof Tensor) {
            if (forceSameDevice && this.device !== other.device) {
                throw new Error("Can not operate on tensors that are not on the same device");
            }

            return other;
        }

        return new Tensor(other, {
            offset: 0,
            device: this.device,
            dtype: this.dtype
        });
    }

    // Utility for binary (two operators involved) element-wise ops
    static elementWiseAB(tA: Tensor, tB: Tensor, op: (tA: number, tB: number) => number): Tensor {
        const outputDtype = Tensor.getResultDtype(tA.dtype, tB.dtype);

        // Both are scalars
        if (tA.shape.length === 0 && tB.shape.length === 0) {
            return new Tensor(op(tA.value[0], tB.value[0]), {
                shape: [],
                strides: [],
                offset: 0,
                numel: 1,
                device: tA.device,
                dtype: outputDtype
            });
        }

        // First tensor is scalar
        if (tA.shape.length === 0) {
            const a = tA.value[0];
            return Tensor.elementWiseSelf(tB.cast(outputDtype), (b) => op(a, b));
        }

        // Second tensor is scalar
        if (tB.shape.length === 0) {
            const b = tB.value[0];
            return Tensor.elementWiseSelf(tA.cast(outputDtype), (a) => op(a, b));
        }

        // Pad + broadcast shape
        const [paddedAStrides, paddedBStrides, paddedAShape, paddedBShape] = Tensor.padShape(tA.strides, tB.strides, tA.shape, tB.shape);
        const outputShape = Tensor.broadcastShapes(paddedAShape, paddedBShape);
        // Get other output info
        const outputStrides = Tensor.getStrides(outputShape);
        const outputSize = Tensor.shapeToSize(outputShape);
        const outputValue = new TypedArray[outputDtype](outputSize);
        // Check fast path conditions of two tensors
        const aFastPath = tA.isContiguous() && tA.numel === outputSize;
        const bFastPath = tB.isContiguous() && tB.numel === outputSize;
        const valueA = tA.value, valueB = tB.value;

        if (aFastPath && bFastPath) {
            // Same shape and both contiguous: walk the two buffers side by side
            const offsetA = tA.offset, offsetB = tB.offset;

            for (let i = 0; i < outputSize; i++) {
                outputValue[i] = op(valueA[i + offsetA], valueB[i + offsetB]);
            }
        } else {
            // Broadcast or strided: find each operand's buffer index for every output position up front.
            // A broadcast dim gets stride 0, so the same element is reused along it
            const indicesA = Tensor.stridedIndices(outputShape, paddedAShape.map((dim, i) => dim === 1 ? 0 : paddedAStrides[i]), tA.offset);
            const indicesB = Tensor.stridedIndices(outputShape, paddedBShape.map((dim, i) => dim === 1 ? 0 : paddedBStrides[i]), tB.offset);

            for (let i = 0; i < outputSize; i++) {
                outputValue[i] = op(valueA[indicesA[i]], valueB[indicesB[i]]);
            }
        }

        return new Tensor(outputValue, {
            shape: outputShape,
            strides: outputStrides,
            offset: 0,
            numel: outputSize,
            device: tA.device,
            dtype: outputDtype
        });
    }

    // Utility for self-inflicting element-wise ops
    static elementWiseSelf(tA: Tensor, op: (tA: number) => number): Tensor {
        // Handle scalar case
        if (tA.shape.length === 0) return new Tensor(op(tA.value[0]), {
            shape: [],
            strides: [],
            offset: 0,
            numel: 1,
            device: tA.device,
            dtype: tA.dtype
        });

        const contiguous = tA.isContiguous();
        const outputShape = tA.shape;
        const outputStrides = contiguous ? tA.strides : Tensor.getStrides(outputShape);
        const outputSize = tA.numel;
        const outputValue = new TypedArray[tA.dtype](outputSize);

        if (contiguous) {
            for (let index = 0; index < outputSize; index++) {
                outputValue[index] = op(tA.value[index + tA.offset]);
            }
        } else {
            const indices = Tensor.stridedIndices(tA.shape, tA.strides, tA.offset);

            for (let index = 0; index < outputSize; index++) {
                outputValue[index] = op(tA.value[indices[index]]);
            }
        }

        return new Tensor(outputValue, {
            shape: outputShape,
            strides: outputStrides,
            offset: 0,
            numel: tA.numel,
            device: tA.device,
            dtype: tA.dtype
        });
    }

    // Utility to do element-wise operation and build a dag node with another tensor
    elementWiseABDAG(
        other: TensorValue | Tensor,
        op: (a: number, b: number) => number,
        thisGrad: (self: Tensor, other: Tensor, outGrad: Tensor) => Tensor = () => new Tensor(0),
        otherGrad: (self: Tensor, other: Tensor, outGrad: Tensor) => Tensor = () => new Tensor(0)
    ): Tensor {
        other = this.handleOther(other);

        const out = Tensor.elementWiseAB(this, other, op);

        if (this.requiresGrad) {
            out.requiresGrad = true;
            out.children.push(this);
        }

        if (other.requiresGrad) {
            out.requiresGrad = true;
            out.children.push(other);
        }

        if (out.requiresGrad) {
            out.gradFn = () => {
                const outGrad = (out.grad as Tensor);
                const selfWithGrad = Tensor.createGraph ? this : this.detach();
                const otherWithGrad = Tensor.createGraph ? other : other.detach();

                if (this.requiresGrad) Tensor.addGrad(this, thisGrad(selfWithGrad, otherWithGrad, outGrad));
                if (other.requiresGrad) Tensor.addGrad(other, otherGrad(selfWithGrad, otherWithGrad, outGrad));
            };
        }

        return out;
    }

    // Utility to do self-inflicting element-wise operation and build a dag node
    elementWiseSelfDAG(
        op: (a: number) => number,
        thisGrad: (self: Tensor, outGrad: Tensor) => Tensor = () => new Tensor(0)
    ): Tensor {
        const out = Tensor.elementWiseSelf(this, op);

        if (this.requiresGrad) {
            out.requiresGrad = true;
            out.children.push(this);
        }

        if (out.requiresGrad) {
            out.gradFn = () => {
                const outGrad = (out.grad as Tensor);
                const selfWithGrad = Tensor.createGraph ? this : this.detach();

                if (this.requiresGrad) Tensor.addGrad(this, thisGrad(selfWithGrad, outGrad));
            };
        }

        return out;
    }

    // Utility to add to gradient of tensor
    static addGrad(tensor: Tensor, accumGrad: Tensor) {
        const axesToSqueeze = [];
        const axesToReduce = [];

        const shape = tensor.shape;
        const gradShape = accumGrad.shape;

        const paddedDims = gradShape.length - shape.length;

        for (let i = 0; i < paddedDims; i++) {
            axesToReduce.push(i);
            axesToSqueeze.push(i);
        }

        for (let i = 0; i < shape.length; i++) {
            if (shape[i] === 1 && gradShape[i + paddedDims] > 1) {
                axesToReduce.push(i + paddedDims);
            }
        }

        const reducedGrad = accumGrad.sum(axesToReduce, true);
        const squeezedGrad = reducedGrad.squeeze(axesToSqueeze);

        const castedGrad = squeezedGrad.cast(tensor.dtype);

        if (typeof tensor.grad === "undefined") {
            // The stored grad must have the tensor's exact shape and be contiguous from offset 0, since backward
            // functions read its buffer directly. If it already is, store it as is - adding it to zeros only copies it
            const sameShape = castedGrad.shape.length === shape.length && castedGrad.shape.every((dim, i) => dim === shape[i]);

            if (sameShape && castedGrad.offset === 0 && castedGrad.isContiguous()) {
                tensor.grad = castedGrad;
            } else {
                // Force default grad to have same shape and dtype as original tensor
                tensor.grad = Tensor.zerosLike(tensor).add(castedGrad);
            }
        } else {
            tensor.grad = tensor.grad.add(castedGrad);
        }
    }

    static normalizeDims(dims: number[], numDims: number): number[] {
        for (let index = 0; index < dims.length; index++) {
            // Handle negative indices
            if (dims[index] < 0) {
                dims[index] += numDims;
            }

            // If dimension out of bound, throw error
            if (dims[index] >= numDims || dims[index] < 0) {
                throw new Error("Dimensions do not exist");
            }
        }

        return dims;
    }

    // Contiguity-related ops
    isContiguous(): boolean {
        const expectedStrides = Tensor.getStrides(this.shape);

        for (let i = 0; i < this.strides.length; i++) {
            if (this.strides[i] !== expectedStrides[i]) {
                return false;
            }
        }

        return true;
    }

    contiguous(): Tensor {
        // Check if scalar
        if (this.shape.length === 0) return this;
        // Check if already contiguous
        if (this.isContiguous()) return this;

        const outputStrides = Tensor.getStrides(this.shape);
        const outputSize = this.numel;
        const outputValue = new TypedArray[this.dtype](outputSize);

        const indices = Tensor.stridedIndices(this.shape, this.strides, this.offset);

        for (let index = 0; index < outputSize; index++) {
            outputValue[index] = this.value[indices[index]];
        }

        const out = new Tensor(outputValue, {
            shape: this.shape,
            strides: outputStrides,
            offset: 0,
            numel: outputSize,
            device: this.device,
            dtype: this.dtype
        });

        // Gradient flow back to the original tensor
        if (this.requiresGrad) {
            out.requiresGrad = true;
            out.children.push(this);
            out.gradFn = () => {
                Tensor.addGrad(this, (out.grad as Tensor));
            };
        }

        return out;
    }

    view(newShape: number[]): Tensor {
        // Verify shape size
        const originalSize = this.numel;
        const outputSize = Tensor.shapeToSize(newShape);

        if (originalSize !== outputSize) {
            throw new Error("Can not create view: incompatible sizes");
        }

        // Verify compatibility (only contiguity for now)
        if (!this.isContiguous()) {
            throw new Error("Can not create view: incompatible metadata");
        }

        const outputStrides = Tensor.getStrides(newShape);
        const out = new Tensor(this.value, {
            shape: newShape,
            strides: outputStrides,
            offset: this.offset,
            numel: outputSize,
            device: this.device,
            dtype: this.dtype
        });

        // Gradient reshaped and flow back to the original tensor
        if (this.requiresGrad) {
            out.requiresGrad = true;
            out.children.push(this);
            out.gradFn = () => {
                Tensor.addGrad(this, (out.grad as Tensor).reshape(this.shape));
            };
        }

        return out;
    }

    reshape(newShape: number[]): Tensor {
        return this.contiguous().view(newShape);
    }

    flatten(startDim = 0, endDim = -1): Tensor {
        // Handle negative indices
        if (startDim < 0) { startDim += this.shape.length }
        if (endDim < 0) { endDim += this.shape.length }

        // If dimension out of bound, throw error
        if (startDim >= this.shape.length || endDim >= this.shape.length || startDim < 0 || endDim < 0) {
            throw new Error("Dimensions do not exist to flatten");
        }

        const newShape = [];
        let middleSize = 1;

        for (let index = 0; index < this.shape.length; index++) {
            // Keep dims before startDim
            if (index < startDim) {
                newShape.push(this.shape[index]);
            }

            // Multiply dims from startDim to endDim
            if (index >= startDim && index <= endDim) {
                middleSize *= this.shape[index];
            }

            // Push new flatten middle
            if (index === endDim) {
                newShape.push(middleSize);
            }

            // Keep dims after endDim
            if (index > endDim) {
                newShape.push(this.shape[index]);
            }
        }

        return this.reshape(newShape);
    }

    // Transpose
    transpose(dim1: number, dim2: number): Tensor {
        // Handle negative indices
        if (dim1 < 0) { dim1 += this.shape.length }
        if (dim2 < 0) { dim2 += this.shape.length }

        // If dimension out of bound, throw error
        if (dim1 >= this.shape.length || dim2 >= this.shape.length || dim1 < 0 || dim2 < 0) {
            throw new Error("Dimensions do not exist to transpose");
        }

        // If same dimension, return view
        if (dim1 === dim2) return this;

        // Create new shape and strides by swapping
        const newShape = [...this.shape];
        const newStrides = [...this.strides];

        [newShape[dim1], newShape[dim2]] = [newShape[dim2], newShape[dim1]];
        [newStrides[dim1], newStrides[dim2]] = [newStrides[dim2], newStrides[dim1]];

        // Create new tensor with same data but swapped shape/strides
        const out = new Tensor(this.value, {
            shape: newShape,
            strides: newStrides,
            offset: this.offset,
            numel: this.numel,
            device: this.device,
            dtype: this.dtype
        });
        out.requiresGrad = this.requiresGrad;

        // Handle gradient if needed
        if (this.requiresGrad) {
            out.children.push(this);
            out.gradFn = () => {
                Tensor.addGrad(this, (out.grad as Tensor).transpose(dim1, dim2));
            };
        }

        return out;
    }

    swapaxes = this.transpose;
    swapdims = this.transpose;

    // Transpose 2D
    t(): Tensor {
        // Verify matrix shape
        if (this.shape.length !== 2) {
            throw new Error("Input is not a matrix");
        }

        return this.transpose(0, 1);
    }

    // Permute
    permute(dims: number[]): Tensor {
        dims = Tensor.normalizeDims(dims, this.shape.length);

        if (dims.length !== this.shape.length || new Set(dims).size !== dims.length) {
            throw new Error("Permutation must specify every dimension exactly once");
        }

        // Compute new shape and strides
        const newShape = new Array(dims.length);
        const newStrides = new Array(dims.length);

        for (let index = 0; index < dims.length; index++) {
            const dim = dims[index];
            newShape[index] = this.shape[dim];
            newStrides[index] = this.strides[dim];
        }

        const out = new Tensor(this.value, {
            shape: newShape,
            strides: newStrides,
            offset: this.offset,
            numel: this.numel,
            device: this.device,
            dtype: this.dtype
        });

        if (this.requiresGrad) {
            out.requiresGrad = true;
            out.children.push(this);
            out.gradFn = () => {
                // Compute inverse permutation
                const inverseAxes = new Array(dims.length);
                for (let i = 0; i < dims.length; i++) {
                    inverseAxes[dims[i]] = i;
                }

                // Permute gradient back to original order
                const permutedGrad = (out.grad as Tensor).permute(inverseAxes);
                Tensor.addGrad(this, permutedGrad);
            };
        }

        return out;
    }

    // Utility for indexing with array of indices
    indexWithArray(indices: number[]): Tensor {
        if (this.shape.length === 0) return this;

        indices = Tensor.normalizeDims(indices, this.shape[0]);

        if (indices.some(i => i < 0 || i >= this.shape[0])) {
            throw new Error(`Index out of bounds for dimension 0 with size ${this.shape[0]}`);
        }

        // Init necessary stuff for indexing
        const reducedShape = this.shape.slice(1);
        const reducedStrides = Tensor.getStrides(reducedShape);
        const elementsPerIndex = Tensor.shapeToSize(reducedShape);

        // Init output data
        const outputShape = [indices.length, ...reducedShape];
        const outputSize = Tensor.shapeToSize(outputShape);
        const outputValue = new TypedArray[this.dtype](outputSize);

        for (let i = 0; i < indices.length; i++) {
            const sourceRowIndex = indices[i];
            const targetStart = i * elementsPerIndex;

            for (let j = 0; j < elementsPerIndex; j++) {
                const fullCoords = Tensor.indexToCoords(j, reducedStrides);
                fullCoords.unshift(sourceRowIndex);
                const sourceIndex = Tensor.coordsToIndex(fullCoords, this.strides);

                outputValue[targetStart + j] = this.value[this.offset + sourceIndex];
            }
        }

        const out = new Tensor(outputValue, {
            shape: outputShape,
            offset: 0,
            numel: outputSize,
            device: this.device,
            dtype: this.dtype
        });

        // Handle gradient
        if (this.requiresGrad) {
            out.requiresGrad = true;
            out.children.push(this);
            out.gradFn = () => {
                const outGrad = out.grad as Tensor;

                // Create zero gradient tensor with original shape
                const grad = Tensor.zerosLike(this);

                // Scatter gradients back to original positions
                for (let i = 0; i < indices.length; i++) {
                    const originalRowIndex = indices[i];
                    const sourceStart = i * elementsPerIndex;

                    for (let j = 0; j < elementsPerIndex; j++) {
                        const fullCoords = Tensor.indexToCoords(j, reducedStrides);
                        fullCoords.unshift(originalRowIndex);
                        const targetIndex = Tensor.coordsToIndex(fullCoords, grad.strides);

                        grad.value[targetIndex] += outGrad.value[sourceStart + j];
                    }
                }

                Tensor.addGrad(this, grad);
            };
        }

        return out;
    }

    // Tensor indexing
    index(indices: Tensor | TensorValue): Tensor {
        const tensorIndices = (indices instanceof Tensor ? indices : new Tensor(indices, { dtype: "int32", device: this.device })).clone();

        if (tensorIndices.shape.length === 0) {
            return this.indexWithArray([tensorIndices.value[0]]).squeeze(0);
        } else {
            const originalShape = tensorIndices.shape;
            const flatIndices = tensorIndices.value;

            const result = this.indexWithArray(Array.from(flatIndices));

            // Reshape to preserve input shape
            const outputShape = [...originalShape, ...this.shape.slice(1)];
            return result.reshape(outputShape);
        }
    }

    // Tensor slicing
    slice(ranges: number[][]): Tensor {
        // Handle scalars
        if (this.shape.length === 0) {
            throw new Error("slice() cannot be applied to a 0-dim tensor");
        }

        const newShape = [];
        const newStrides = [];
        const starts: number[] = [];
        let newOffset = this.offset;

        // Pad ranges to match tensor dimensions
        const paddedRanges = [...ranges];
        while (paddedRanges.length < this.shape.length) {
            paddedRanges.push([]);
        }

        for (let i = 0; i < this.shape.length; i++) {
            const range = paddedRanges[i] ?? [];
            const dimSize = this.shape[i];
            const stride = this.strides[i];

            // Default values
            let start = range[0] ?? 0;
            let end = range[1] ?? dimSize;
            let step = range[2] ?? 1;

            // Handle negative indices
            if (start < 0) start += dimSize;
            if (end < 0) end += dimSize;

            // Clamp to valid range
            start = Math.max(0, Math.min(start, dimSize));
            end = Math.max(0, Math.min(end, dimSize));

            // Calculate new dimension size
            const newDimSize = step > 0
                ? Math.max(0, Math.ceil((end - start) / step))
                : Math.max(0, Math.ceil((start - end) / Math.abs(step)));

            newShape.push(newDimSize);
            newStrides.push(stride * step);
            starts.push(start);

            newOffset += start * stride;
        }

        const out = new Tensor(this.value, {
            shape: newShape,
            strides: newStrides,
            offset: newOffset,
            device: this.device,
            dtype: this.dtype
        });

        if (this.requiresGrad) {
            out.requiresGrad = true;
            out.children.push(this);
            out.gradFn = () => {
                // Create zero tensor of original shape
                const grad = Tensor.zerosLike(this);
                // Upstream grad
                const outGrad = out.grad as Tensor;

                const totalElements = outGrad.numel;

                for (let i = 0; i < totalElements; i++) {
                    // Convert flat index to coordinates in sliced tensor
                    const slicedCoords = Tensor.indexToCoords(i, outGrad.strides);

                    // Map back to original coordinates
                    const originalCoords = new Array(slicedCoords.length);

                    for (let dim = 0; dim < slicedCoords.length; dim++) {
                        const coord = slicedCoords[dim];
                        const step = paddedRanges[dim]?.[2] ?? 1;
                        // Same normalized, clamped start as the forward pass
                        originalCoords[dim] = starts[dim] + coord * step;
                    }

                    // Get flat indices with offsets
                    const srcIndex = Tensor.coordsToIndex(slicedCoords, outGrad.strides) + outGrad.offset;
                    const targetIndex = Tensor.coordsToIndex(originalCoords, grad.strides) + grad.offset;

                    // Accumulate gradient
                    grad.value[targetIndex] += outGrad.value[srcIndex];
                }

                Tensor.addGrad(this, grad);
            };
        }

        return out;
    }

    // Tensor chunk
    chunk(chunks: number, dim = 0): Tensor[] {
        // Handle negative indices
        if (dim < 0) { dim += this.shape.length }

        // If dimension out of bound, throw error
        if (dim >= this.shape.length || dim < 0) {
            throw new Error("Dimension does not exist to chunk");
        }

        const sliceOpt = new Array(this.shape.length);

        for (let index = 0; index < sliceOpt.length; index++) {
            sliceOpt[index] = [];
        }

        const dimSize = this.shape[dim];
        const chunkDimSize = Math.ceil(dimSize / chunks);
        const results = [];

        for (let index = 0; index < dimSize; index += chunkDimSize) {
            sliceOpt[dim] = [index, Math.min(index + chunkDimSize, dimSize)];
            results.push(this.slice(sliceOpt));
        }

        return results;
    }

    // Tensor expansion
    expand(newShape: number[]): Tensor {
        // Handle scalars
        let self: Tensor = this;

        if (this.shape.length === 0) {
            self = self.unsqueeze(0);
        }

        // Pad shapes to same length
        const ndim = Math.max(self.shape.length, newShape.length);
        const oldShape = [...Array(ndim - self.shape.length).fill(1), ...self.shape];
        const oldStrides = [...Array(ndim - self.strides.length).fill(0), ...self.strides];
        const targetShape = [...Array(ndim - newShape.length).fill(1), ...newShape];
        const newStrides = new Array(ndim);

        for (let i = 0; i < ndim; i++) {
            if (oldShape[i] === targetShape[i]) {
                newStrides[i] = oldStrides[i];
            } else if (oldShape[i] === 1) {
                newStrides[i] = 0;
            } else {
                throw new Error(`Cannot expand dimension of size ${oldShape[i]} to ${targetShape[i]}`);
            }
        }

        const out = new Tensor(self.value, {
            shape: targetShape,
            strides: newStrides,
            offset: self.offset,
            device: self.device,
            dtype: self.dtype
        });

        if (self.requiresGrad) {
            out.requiresGrad = true;
            out.children.push(self);
            out.gradFn = () => {
                Tensor.addGrad(self, out.grad as Tensor);
            }
        }

        return out;
    }

    // Tensor unfold
    unfold(dim: number, size: number, step: number): Tensor {
        // Handle negative indexing
        if (dim < 0) { dim += this.shape.length; }

        // If dimension out of bound, throw error
        if (dim >= this.shape.length || dim < 0) {
            throw new Error("Dimension does not exist to apply unfold");
        }

        // Verify size and step
        if (size <= 0 || step <= 0) throw new Error("size and step must be greater than 0");

        const dimSize = this.shape[dim];

        // Verify size against dimension size
        if (size > dimSize) throw new Error("size can not be greater than dimension size");

        const outSize = Math.floor((dimSize - size) / step) + 1;

        const newShape = [...this.shape, size];
        const newStrides = [...this.strides, this.strides[dim]];

        newShape[dim] = outSize;
        newStrides[dim] = this.strides[dim] * step;

        const out = new Tensor(this.value, {
            shape: newShape,
            strides: newStrides,
            offset: this.offset,
            dtype: this.dtype,
            device: this.device
        });

        if (this.requiresGrad) {
            out.requiresGrad = true;
            out.children.push(this);
            out.gradFn = () => {
                const outGrad = out.grad as Tensor;
                const grad = Tensor.zerosLike(this);

                for (let i = 0; i < out.numel; i++) {
                    const coords = Tensor.indexToCoords(i, Tensor.getStrides(outGrad.shape));
                    const windowIdx = coords[dim];
                    const withinWindow = coords[coords.length - 1];
                    coords[dim] = windowIdx * step + withinWindow;
                    coords.pop();
                    const sourceIdx = Tensor.coordsToIndex(coords, Tensor.getStrides(grad.shape));
                    grad.value[sourceIdx] += outGrad.value[i];
                }

                Tensor.addGrad(this, grad);
            };
        }

        return out;
    }

    // Tensor padding
    pad(pad: number[], mode = "constant", value = 0): Tensor {
        const original = this.clone().contiguous(); // This is needed for index padding to work
        const outputShape = [...original.shape];
        const paddingPerDim: { left: number, right: number }[] = [];

        for (let i = 0; i < original.shape.length; i++) {
            const left = pad[(original.shape.length - 1 - i) * 2] || 0;
            const right = pad[(original.shape.length - 1 - i) * 2 + 1] || 0;
            paddingPerDim[i] = { left, right };
            outputShape[i] += left + right;
        }

        const outputSize = Tensor.shapeToSize(outputShape);

        if (mode === "constant") {
            const outputValue = new TypedArray[original.dtype](outputSize).fill(value);
            const outputStrides = Tensor.getStrides(outputShape);

            for (let index = 0; index < original.numel; index++) {
                const coords = Tensor.indexToCoords(index, original.strides);

                let paddedIndex = 0;

                // Pad each coord
                for (let j = 0; j < original.shape.length; j++) {
                    const shiftedCoord = coords[j] + paddingPerDim[j].left;
                    paddedIndex += shiftedCoord * outputStrides[j];
                }

                outputValue[paddedIndex] = original.value[index];
            }

            const out = new Tensor(outputValue, {
                shape: outputShape,
                strides: outputStrides,
                offset: 0,
                dtype: original.dtype,
                device: original.device
            });

            if (original.requiresGrad) {
                out.requiresGrad = true;
                out.children.push(original);
                out.gradFn = () => {
                    const outGrad = out.grad as Tensor;
                    const gradValue = new TypedArray[original.dtype](original.numel);
                    const gradStrides = Tensor.getStrides(original.shape);

                    for (let index = 0; index < gradValue.length; index++) {
                        const coords = Tensor.indexToCoords(index, gradStrides);

                        let paddedIndex = 0;

                        // Pad each coord
                        for (let j = 0; j < original.shape.length; j++) {
                            const shiftedCoord = coords[j] + paddingPerDim[j].left;
                            paddedIndex += shiftedCoord * outputStrides[j];
                        }

                        gradValue[index] = outGrad.value[paddedIndex];
                    }

                    Tensor.addGrad(original, new Tensor(gradValue, {
                        shape: original.shape,
                        strides: gradStrides,
                        offset: 0,
                        dtype: original.dtype,
                        device: original.device
                    }));
                };
            }

            return out;
        } else {
            throw new Error(`Padding mode not supported: "${mode}"`);
        }
    }

    // Tensor concatentation
    cat(other: Tensor | TensorValue, dim = 0): Tensor {
        other = this.handleOther(other);

        // Handle scalars
        if (this.shape.length === 0 || other.shape.length === 0) {
            throw new Error("Can not concatenate scalars");
        }

        // Handle negative indices
        if (dim < 0) { dim += this.shape.length }

        // If dimension out of bound, throw error
        if (dim >= this.shape.length || dim < 0) {
            throw new Error("Dimension does not exist to concatenate");
        }

        // If shape does not match, throw error
        if (this.shape.length !== other.shape.length) {
            throw new Error("Shape does not match to concatenate");
        }

        const outputShape = new Array(this.shape.length);

        for (let currentDim = 0; currentDim < this.shape.length; currentDim++) {
            if (currentDim === dim) {
                outputShape[currentDim] = this.shape[currentDim] + other.shape[currentDim];
            } else if (this.shape[currentDim] !== other.shape[currentDim]) {
                throw new Error("Shape does not match to concatenate");
            } else {
                outputShape[currentDim] = this.shape[currentDim];
            }
        }

        const outputSize = Tensor.shapeToSize(outputShape);
        const outputStrides = Tensor.getStrides(outputShape);
        const outputDtype = Tensor.getResultDtype(this.dtype, other.dtype);
        const outputValue = new TypedArray[outputDtype](outputSize);

        for (let outIndex = 0; outIndex < outputSize; outIndex++) {
            const coords = Tensor.indexToCoords(outIndex, outputStrides);

            // Check which tensor this output position comes from
            if (coords[dim] < this.shape[dim]) {
                // Comes from this tensor
                const srcIndex = Tensor.coordsToIndex(coords, this.strides);
                outputValue[outIndex] = this.value[srcIndex + this.offset];
            } else {
                // Comes from other tensor - adjust coordinate in concat dimension
                const otherCoords = [...coords];
                otherCoords[dim] -= this.shape[dim];
                const srcIndex = Tensor.coordsToIndex(otherCoords, other.strides);
                outputValue[outIndex] = other.value[srcIndex + other.offset];
            }
        }

        const out = new Tensor(outputValue, {
            shape: outputShape,
            strides: outputStrides,
            offset: 0,
            numel: outputSize,
            device: this.device,
            dtype: outputDtype
        });

        if (this.requiresGrad) {
            out.requiresGrad = true;
            out.children.push(this);
        }

        if (other.requiresGrad) {
            out.requiresGrad = true;
            out.children.push(other);
        }

        if (out.requiresGrad) {
            out.gradFn = () => {
                const outGrad = (out.grad as Tensor);
                const thisRanges = new Array(this.shape.length);
                const otherRanges = new Array(other.shape.length);

                for (let currentDim = 0; currentDim < this.shape.length; currentDim++) {
                    if (currentDim === dim) {
                        thisRanges[currentDim] = [0, this.shape[currentDim], 1];
                        otherRanges[currentDim] = [this.shape[currentDim], outputShape[currentDim], 1];
                    } else {
                        thisRanges[currentDim] = [];
                        otherRanges[currentDim] = [];
                    }
                }

                Tensor.addGrad(this, outGrad.slice(thisRanges));
                Tensor.addGrad(other, outGrad.slice(otherRanges));
            };
        }

        return out;
    }

    // Tensor stack
    stack(others: (Tensor | TensorValue)[], dim = 0): Tensor {
        let out = this.unsqueeze(dim);

        for (let index = 0; index < others.length; index++) {
            const other = this.handleOther(others[index]).unsqueeze(dim);

            out = out.cat(other, dim);
        }

        return out;
    }

    // Tensor squeeze
    squeeze(dims?: number[] | number): Tensor {
        if (this.shape.length === 0) return this;
        if (typeof dims === "number") { dims = [dims]; }
        if (typeof dims === "undefined") {
            const shape = this.shape;

            dims = [];

            for (let index = 0; index < shape.length; index++) {
                if (shape[index] === 1) {
                    dims.push(index);
                }
            }
        }

        dims = Tensor.normalizeDims(dims, this.shape.length);

        // Remove size-1 dims only
        const outShape: number[] = [], outStrides: number[] = [];

        for (let index = 0; index < this.shape.length; index++) {
            const dim = this.shape[index];
            const stride = this.strides[index];

            if (dims.includes(index)) {
                if (dim !== 1) throw new Error(`Can not squeeze dim with size ${dim}`);
            } else {
                outShape.push(dim);
                outStrides.push(stride);
            }
        }

        const outValue = outShape.length === 0 ? this.value[this.offset] : this.value;
        const out = new Tensor(outValue, {
            shape: outShape,
            strides: outStrides,
            offset: this.offset,
            numel: this.numel,
            device: this.device,
            dtype: this.dtype
        });

        // Set up gradient if needed
        if (this.requiresGrad) {
            out.requiresGrad = true;
            out.children.push(this);
            out.gradFn = () => {
                const sortedDims = [...dims].sort((a, b) => a - b);
                let restoredGrad = (out.grad as Tensor);

                for (let i = 0; i < sortedDims.length; i++) {
                    restoredGrad = restoredGrad.unsqueeze(sortedDims[i]);
                }

                Tensor.addGrad(this, restoredGrad);
            };
        }

        return out;
    }

    // Tensor unsqueeze - adds dimension of size 1 at specified position
    unsqueeze(dim: number): Tensor {
        // Handle negative indices
        if (dim < 0) { dim += this.shape.length + 1 }

        // If dimension out of bound, throw error
        if (dim > this.shape.length || dim < 0) {
            throw new Error("Dimension does not exist to unsqueeze");
        }

        let thisValue = this.value;

        // Insert size-1 dimension at specified position
        const newShape = [...this.shape];
        newShape.splice(dim, 0, 1);

        // New stride
        const newStrides = [...this.strides];
        let newDimStride;
        if (dim >= this.shape.length) {
            // Inserting at the back: use 1
            newDimStride = 1;
        } else {
            // Inserting before dim: use current stride * current shape
            newDimStride = this.strides[dim] * this.shape[dim];
        }
        newStrides.splice(dim, 0, newDimStride);

        const out = new Tensor(thisValue, {
            shape: newShape,
            strides: newStrides,
            offset: this.offset,
            numel: this.numel,
            device: this.device,
            dtype: this.dtype
        });

        // Set up gradient if needed
        if (this.requiresGrad) {
            out.requiresGrad = true;
            out.children.push(this);
            out.gradFn = () => {
                Tensor.addGrad(this, (out.grad as Tensor).squeeze(dim));
            };
        }

        return out;
    }

    // Tensor sort
    sort(dim = -1, descending = false): Tensor {
        if (dim < 0) { dim += this.shape.length }

        // If dimension out of bound, throw error
        if (dim >= this.shape.length || dim < 0) {
            throw new Error("Dimension does not exist to sort");
        }

        // Copy if not contiguous
        const outputSize = this.numel;
        const outputShape = this.shape;
        const outputValue = new TypedArray[this.dtype](outputSize);
        const outputStrides = Tensor.getStrides(outputShape);

        if (this.isContiguous()) {
            // Fast path: direct copy
            outputValue.set(this.value.subarray(this.offset, this.offset + outputSize));
        } else {
            // Slow path: coordinate conversion
            for (let flatIndex = 0; flatIndex < outputSize; flatIndex++) {
                const coords = Tensor.indexToCoords(flatIndex, outputStrides);
                const originalIndex = Tensor.coordsToIndex(coords, this.strides);
                outputValue[flatIndex] = this.value[originalIndex + this.offset];
            }
        }

        // Calculate dimensions for gather-scatter
        const dimSize = outputShape[dim];
        const outerSize = outputShape.slice(0, dim).reduce((a, b) => a * b, 1);
        const innerSize = outputShape.slice(dim + 1).reduce((a, b) => a * b, 1);

        // Store permutation indices for gradient
        const permutation = new Array(outputSize);

        // Sort each group independently
        for (let outer = 0; outer < outerSize; outer++) {
            for (let inner = 0; inner < innerSize; inner++) {
                // Gather: collect elements along the sort dimension
                type Element = { value: number, dimIdx: number };
                const group: Element[] = [];

                for (let i = 0; i < dimSize; i++) {
                    const flatIdx = outer * (dimSize * innerSize) + i * innerSize + inner;
                    group.push({
                        value: outputValue[flatIdx],
                        dimIdx: i
                    });
                }

                // Sort this group by value
                group.sort((a, b) => descending ? b.value - a.value : a.value - b.value);

                // Scatter: write back sorted values and record permutation
                for (let i = 0; i < dimSize; i++) {
                    const flatIdx = outer * (dimSize * innerSize) + i * innerSize + inner;
                    outputValue[flatIdx] = group[i].value;

                    // Record where this element came from (for gradient)
                    const originalFlatIdx = outer * (dimSize * innerSize) + group[i].dimIdx * innerSize + inner;
                    permutation[flatIdx] = originalFlatIdx;
                }
            }
        }

        const out = new Tensor(outputValue, {
            shape: outputShape,
            strides: outputStrides,
            offset: 0,
            numel: outputSize,
            device: this.device,
            dtype: this.dtype
        });

        // Gradient setup
        if (this.requiresGrad) {
            out.requiresGrad = true;
            out.children.push(this);
            out.gradFn = () => {
                const outGrad = out.grad as Tensor;

                // Scatter output gradients back to original positions
                const inputGradValue = new TypedArray[this.dtype](outputSize);

                for (let sortedIdx = 0; sortedIdx < outputSize; sortedIdx++) {
                    const originalIdx = permutation[sortedIdx];
                    inputGradValue[originalIdx] = outGrad.value[sortedIdx];
                }

                const inputGrad = new Tensor(inputGradValue, {
                    shape: outputShape,
                    strides: outputStrides,
                    offset: 0,
                    numel: outputSize,
                    device: this.device,
                    dtype: this.dtype
                });

                Tensor.addGrad(this, inputGrad);
            }
        }

        return out;
    }

    // Top-k sampling
    topk(k: number, dim = -1, largest = true): Tensor {
        if (dim < 0) { dim += this.shape.length }

        // If dimension out of bound, throw error
        if (dim >= this.shape.length || dim < 0) {
            throw new Error("Dimension does not exist to get topk");
        }

        const dimRanges = new Array(this.shape.length);

        for (let index = 0; index < dimRanges.length; index++) {
            if (index === dim) {
                dimRanges[index] = [0, k];
            } else {
                dimRanges[index] = [];
            }
        }

        return this.sort(dim, largest).slice(dimRanges);
    }

    // Generic reduction operation handler
    static reduce(
        tensor: Tensor,
        dims: number[] | number | undefined,
        keepDims: boolean,
        config: {
            identity: number;
            operation: (accumulator: number, value: number) => number;
            postProcess?: (options: { values: MemoryBuffer, dimSize: number }) => void;
            needsShareCounts?: boolean;
            needsNonZeroProducts?: boolean;
            gradientFn: (options: {
                outputValue: MemoryBuffer,
                originalValue: MemoryBuffer,
                dimSize: number,
                shareCounts: MemoryBuffer,
                nonZeroProducts: MemoryBuffer,
                realIndex: number,
                outIndex: number
            }) => number;
        }
    ): Tensor {
        if (tensor.shape.length === 0) return tensor;

        if (typeof dims === "undefined") {
            dims = new Array(tensor.shape.length);

            for (let index = 0; index < dims.length; index++) {
                dims[index] = index;
            }
        }

        if (Array.isArray(dims)) {
            dims = Tensor.normalizeDims(dims, tensor.shape.length);
            const sortedDims = dims.sort((a, b) => b - a);

            let reducedThis: Tensor = tensor;

            for (let i = 0; i < sortedDims.length; i++) {
                reducedThis = Tensor.reduce(reducedThis, sortedDims[i], true, config);
            }

            return keepDims ? reducedThis : reducedThis.squeeze(dims);
        }

        // Handle negative indices and out of bound dims for a single dim
        dims = Tensor.normalizeDims([dims], tensor.shape.length)[0];

        const dimSize = tensor.shape[dims];
        const outputShape = tensor.shape.map((dim, i) => dims === i ? 1 : dim);
        const outputStrides = Tensor.getStrides(outputShape);
        const outputSize = Tensor.shapeToSize(outputShape);
        const outputValue = new TypedArray[tensor.dtype](outputSize).fill(config.identity);
        const originalSize = tensor.numel;
        const originalValue = tensor.value;
        const linearStrides = Tensor.getStrides(tensor.shape);

        // Forward pass
        for (let flatIndex = 0; flatIndex < originalSize; flatIndex++) {
            // Convert linear index to coordinates using contiguous strides
            const coords = Tensor.indexToCoords(flatIndex, linearStrides);

            // Convert coordinates to actual strided index
            const realFlatIndex = Tensor.coordsToIndex(coords, tensor.strides) + tensor.offset;

            // Convert coords to reduced index
            coords[dims] = 0;
            const outFlatIndex = Tensor.coordsToIndex(coords, outputStrides);

            // Apply op
            outputValue[outFlatIndex] = config.operation(outputValue[outFlatIndex], originalValue[realFlatIndex]);
        }

        // Post-process if needed (e.g., divide by count for mean)
        if (config.postProcess) {
            config.postProcess({ values: outputValue, dimSize });
        }

        const out = new Tensor(outputValue, {
            shape: outputShape,
            strides: outputStrides,
            offset: 0,
            numel: outputSize,
            device: tensor.device,
            dtype: tensor.dtype
        });

        // Gradient setup
        if (tensor.requiresGrad) {
            out.requiresGrad = true;
            out.children.push(tensor);
            out.gradFn = () => {
                let shareCounts = new TypedArray[tensor.dtype]();
                let nonZeroProducts = new TypedArray[tensor.dtype]();

                if (config.needsShareCounts || config.needsNonZeroProducts) {
                    if (config.needsShareCounts) shareCounts = new TypedArray[tensor.dtype](outputSize).fill(0);
                    if (config.needsNonZeroProducts) nonZeroProducts = new TypedArray[tensor.dtype](outputSize).fill(1);

                    for (let flatIndex = 0; flatIndex < originalSize; flatIndex++) {
                        // Convert linear index to coordinates using contiguous strides
                        const coords = Tensor.indexToCoords(flatIndex, linearStrides);

                        // Convert coordinates to actual strided index
                        const realFlatIndex = Tensor.coordsToIndex(coords, tensor.strides) + tensor.offset;

                        // Convert coords to reduced index
                        coords[dims] = 0;
                        const outFlatIndex = Tensor.coordsToIndex(coords, outputStrides);

                        const value = originalValue[realFlatIndex];

                        if (config.needsShareCounts) {
                            // We collect how many elements share the same max value first
                            shareCounts[outFlatIndex] += outputValue[outFlatIndex] === value ? 1 : 0;
                        }

                        if (config.needsNonZeroProducts && value !== 0) {
                            // Product of the nonzero elements, for prod's gradient when a slice has one zero
                            nonZeroProducts[outFlatIndex] *= value;
                        }
                    }
                }

                const gradValue = new TypedArray[tensor.dtype](originalSize);

                for (let flatIndex = 0; flatIndex < originalSize; flatIndex++) {
                    // Convert linear index to coordinates using contiguous strides
                    const coords = Tensor.indexToCoords(flatIndex, linearStrides);

                    // Convert coordinates to actual strided index
                    const realFlatIndex = Tensor.coordsToIndex(coords, tensor.strides) + tensor.offset;

                    // Convert coords to reduced index
                    coords[dims] = 0;
                    const outFlatIndex = Tensor.coordsToIndex(coords, outputStrides);

                    gradValue[flatIndex] = config.gradientFn({
                        outputValue,
                        originalValue: tensor.value,
                        dimSize,
                        shareCounts,
                        nonZeroProducts,
                        realIndex: realFlatIndex,
                        outIndex: outFlatIndex
                    });
                }

                const localGrad = new Tensor(gradValue, {
                    shape: tensor.shape,
                    offset: 0,
                    numel: tensor.numel,
                    device: tensor.device,
                    dtype: tensor.dtype
                });
                Tensor.addGrad(tensor, (out.grad as Tensor).mul(localGrad));
            };
        }

        return keepDims ? out : out.squeeze(dims);
    }

    // Generic arg reduction operation handler
    static reduceArg(
        tensor: Tensor,
        dim: number,
        keepDim: boolean,
        config: {
            identity: number;
            isBetter: (accumulator: number, value: number) => boolean;
        }
    ): Tensor {
        if (tensor.shape.length === 0) return tensor;

        // Handle negative indexing
        if (dim < 0) { dim += tensor.shape.length; }

        // If dimension out of bound, throw error
        if (dim >= tensor.shape.length || dim < 0) {
            throw new Error("Dimension does not exist to apply arg reduction");
        }

        const dimSize = tensor.shape[dim];
        const outputShape = tensor.shape.map((d, i) => dim === i ? 1 : d);
        const outputStrides = Tensor.getStrides(outputShape);
        const outputSize = tensor.numel / dimSize;
        const bestValues = new TypedArray[tensor.dtype](outputSize).fill(config.identity);
        const bestIndices = new Int32Array(outputSize).fill(0);
        const linearStrides = Tensor.getStrides(tensor.shape);

        // Forward pass
        for (let flatIndex = 0; flatIndex < tensor.numel; flatIndex++) {
            // Convert linear index to coordinates using contiguous strides
            const coords = Tensor.indexToCoords(flatIndex, linearStrides);
            // Coordinate in current dim
            const dimCoord = coords[dim];
            // Convert coordinates to actual strided index
            const realFlatIndex = Tensor.coordsToIndex(coords, tensor.strides) + tensor.offset;
            // Convert coords to reduced index
            coords[dim] = 0;
            const outFlatIndex = Tensor.coordsToIndex(coords, outputStrides);

            // Check if current value is better to swap
            const val = tensor.value[realFlatIndex];
            if (config.isBetter(val, bestValues[outFlatIndex])) {
                bestValues[outFlatIndex] = val;
                bestIndices[outFlatIndex] = dimCoord;
            }
        }

        const out = new Tensor(bestIndices, {
            shape: outputShape,
            strides: outputStrides,
            offset: 0,
            numel: outputSize,
            device: tensor.device,
            dtype: "int32"
        });

        return keepDim ? out : out.squeeze(dim);
    }

    // Tensor argmax
    argmax(dim: number, keepDim = false): Tensor {
        return Tensor.reduceArg(
            this,
            dim,
            keepDim,
            {
                identity: -Infinity,
                isBetter: (a, b) => a > b
            }
        );
    }

    // Tensor argmin
    argmin(dim: number, keepDim = false): Tensor {
        return Tensor.reduceArg(
            this,
            dim,
            keepDim,
            {
                identity: Infinity,
                isBetter: (a, b) => a < b
            }
        );
    }

    // Simplified reduction operations
    sum(dims?: number[] | number, keepDims = false): Tensor {
        return Tensor.reduce(this, dims, keepDims, {
            identity: 0,
            operation: (a, b) => a + b,
            gradientFn: ({ }) => 1
        });
    }

    prod(dims?: number[] | number, keepDims = false): Tensor {
        return Tensor.reduce(this, dims, keepDims, {
            identity: 1,
            operation: (a, b) => a * b,
            needsShareCounts: true,
            needsNonZeroProducts: true,
            gradientFn: ({ outputValue, originalValue, shareCounts, nonZeroProducts, realIndex, outIndex }) => {
                const value = originalValue[realIndex];

                // No zero in the slice: the product of the others is product / value
                if (outputValue[outIndex] !== 0) return outputValue[outIndex] / value;

                // Exactly one zero: it gets the product of the others, everything else gets 0. Two or more zeros: all 0
                return value === 0 && shareCounts[outIndex] === 1 ? nonZeroProducts[outIndex] : 0;
            }
        });
    }

    mean(dims?: number[] | number, keepDims = false): Tensor {
        return Tensor.reduce(this, dims, keepDims, {
            identity: 0,
            operation: (a, b) => a + b,
            postProcess: ({ values, dimSize }) => {
                for (let i = 0; i < values.length; i++) {
                    values[i] /= dimSize;
                }
            },
            gradientFn: ({ dimSize }) => 1 / dimSize
        });
    }

    max(dims?: number[] | number, keepDims = false): Tensor {
        return Tensor.reduce(this, dims, keepDims, {
            identity: -Infinity,
            operation: (a, b) => Math.max(a, b),
            needsShareCounts: true,
            gradientFn: ({ outputValue, originalValue, shareCounts, realIndex, outIndex }) =>
                outputValue[outIndex] === originalValue[realIndex] ? 1 / shareCounts[outIndex] : 0
        });
    }

    min(dims?: number[] | number, keepDims = false): Tensor {
        return Tensor.reduce(this, dims, keepDims, {
            identity: Infinity,
            operation: (a, b) => Math.min(a, b),
            needsShareCounts: true,
            gradientFn: ({ outputValue, originalValue, shareCounts, realIndex, outIndex }) =>
                outputValue[outIndex] === originalValue[realIndex] ? 1 / shareCounts[outIndex] : 0
        });
    }

    // Tensor all condition reduction
    all(dims?: number[] | number, keepDims: boolean = false): Tensor {
        return this.min(dims, keepDims).ne(0);
    }

    // Tensor any condition reduction
    any(dims?: number[] | number, keepDims: boolean = false): Tensor {
        return this.max(dims, keepDims).ne(0);
    }

    // Tensor variance reduction
    var(dims?: number[] | number, keepDims: boolean = false): Tensor {
        const mean = this.mean(dims, true);

        return this.sub(mean).square().mean(dims, keepDims);
    }

    // Tensor standard deviation reduction
    std(dims?: number[] | number, keepDims: boolean = false): Tensor {
        return this.var(dims, keepDims).sqrt();
    }

    // Tensor (stable) softmax
    softmax(dim: number = -1): Tensor {
        if (this.shape.length === 0) return this;

        // Handle negative indexing
        if (dim < 0) { dim += this.shape.length; }

        // If dimension out of bound, throw error
        if (dim >= this.shape.length || dim < 0) {
            throw new Error("Dimension does not exist to apply softmax");
        }

        const maxVals = this.max(dim, true);
        const shifted = this.sub(maxVals);
        const expVals = shifted.exp();
        const sumExp = expVals.sum(dim, true);
        return expVals.div(sumExp);
    }

    // Tensor (stable) softmin
    softmin(dim: number = -1): Tensor {
        if (this.shape.length === 0) return this;

        // Handle negative indexing
        if (dim < 0) { dim += this.shape.length; }

        // If dimension out of bound, throw error
        if (dim >= this.shape.length || dim < 0) {
            throw new Error("Dimension does not exist to apply softmin");
        }

        const minVals = this.min(dim, true);
        const shifted = minVals.sub(this);
        const expVals = shifted.exp();
        const sumExp = expVals.sum(dim, true);
        return expVals.div(sumExp);
    }

    // Tensor (stable) logsumexp
    logsumexp(dim: number = -1): Tensor {
        if (this.shape.length === 0) return this;

        // Handle negative indexing
        if (dim < 0) { dim += this.shape.length; }

        // If dimension out of bound, throw error
        if (dim >= this.shape.length || dim < 0) {
            throw new Error("Dimension does not exist to apply logsumexp");
        }

        const max = this.max(dim, true);
        const shift = max.maskedFill(max.abs().eq(Infinity), 0);

        return shift.add(this.sub(shift).exp().sum(dim, true).log());
    }

    // Tensor (stable) logsumexp
    logSoftmax(dim: number = -1): Tensor {
        if (this.shape.length === 0) return this;

        // Handle negative indexing
        if (dim < 0) { dim += this.shape.length; }

        // If dimension out of bound, throw error
        if (dim >= this.shape.length || dim < 0) {
            throw new Error("Dimension does not exist to apply logsumexp");
        }

        return this.sub(this.logsumexp(dim));
    }

    // Tensor (stable) logaddexp
    logaddexp(other: TensorValue | Tensor): Tensor {
        other = this.handleOther(other);

        const max = this.maximum(other);
        const exp1 = this.sub(max).exp();
        const exp2 = other.sub(max).exp();

        return max.add(exp1.add(exp2).log());
    }

    // Tensor linear interpolation
    lerp(end: TensorValue | Tensor, weight: TensorValue | Tensor): Tensor {
        end = this.handleOther(end);
        weight = this.handleOther(weight);

        return this.add(weight.mul(end.sub(this)));
    }

    // Tensor element-wise addition
    add(other: TensorValue | Tensor): Tensor {
        return this.elementWiseABDAG(
            other,
            (a, b) => a + b,
            (self, other, outGrad) => outGrad,
            (self, other, outGrad) => outGrad
        );
    }

    // Tensor element-wise subtraction
    sub(other: TensorValue | Tensor): Tensor {
        return this.elementWiseABDAG(
            other,
            (a, b) => a - b,
            (self, other, outGrad) => outGrad,
            (self, other, outGrad) => outGrad.neg()
        );
    }

    subtract = this.sub;

    // Tensor element-wise multiplication
    mul(other: TensorValue | Tensor): Tensor {
        return this.elementWiseABDAG(
            other,
            (a, b) => a * b,
            (self, other, outGrad) => outGrad.mul(other),
            (self, other, outGrad) => outGrad.mul(self)
        );
    }

    multiply = this.mul;

    // Tensor element-wise power
    pow(other: TensorValue | Tensor): Tensor {
        return this.elementWiseABDAG(
            other,
            (a, b) => a ** b,
            (self, other, outGrad) => outGrad.mul(other.mul(self.pow(other.sub(1))).maskedFill(other.eq(0), 0)),
            (self, other, outGrad) => outGrad.mul(self.pow(other).mul(self.log()).maskedFill(self.eq(0).logicalAnd(other.ge(0)), 0))
        );
    }

    // Tensor element-wise division
    div(other: TensorValue | Tensor): Tensor {
        return this.elementWiseABDAG(
            other,
            (a, b) => a / b,
            (self, other, outGrad) => outGrad.div(other),
            (self, other, outGrad) => outGrad.mul(self.neg().div(other.square()))
        );
    }

    divide = this.div;

    // Tensor element-wise modulo
    remainder(other: TensorValue | Tensor): Tensor {
        return this.elementWiseABDAG(
            other,
            (a, b) => {
                // Floored modulo like torch.remainder: the result has the sign of the divisor
                const r = a % b;
                return r !== 0 && (r < 0) !== (b < 0) ? r + b : r;
            },
            (self, other, outGrad) => outGrad,
            (self, other, outGrad) => outGrad.mul(self.div(other).floor().neg())
        );
    }

    // Tensor element-wise greater or equal comparison
    ge(other: TensorValue | Tensor): Tensor {
        return this.elementWiseABDAG(
            other,
            (a, b) => a >= b ? 1 : 0
        );
    }

    greaterEqual = this.ge;

    // Tensor element-wise less or equal comparison
    le(other: TensorValue | Tensor): Tensor {
        return this.elementWiseABDAG(
            other,
            (a, b) => a <= b ? 1 : 0
        );
    }

    lessEqual = this.le;

    // Tensor element-wise greater-than comparison
    gt(other: TensorValue | Tensor): Tensor {
        return this.elementWiseABDAG(
            other,
            (a, b) => a > b ? 1 : 0
        );
    }

    greater = this.gt;

    // Tensor element-wise less-than comparison
    lt(other: TensorValue | Tensor): Tensor {
        return this.elementWiseABDAG(
            other,
            (a, b) => a < b ? 1 : 0
        );
    }

    less = this.lt;

    // Tensor element-wise equality comparison
    eq(other: TensorValue | Tensor): Tensor {
        return this.elementWiseABDAG(
            other,
            (a, b) => a === b ? 1 : 0
        );
    }

    equal = this.eq;

    // Tensor element-wise not equality comparison
    ne(other: TensorValue | Tensor): Tensor {
        return this.elementWiseABDAG(
            other,
            (a, b) => a !== b ? 1 : 0
        );
    }

    notEqual = this.ne;

    // Tensor element-wise logical and
    logicalAnd(other: TensorValue | Tensor): Tensor {
        return this.elementWiseABDAG(
            other,
            (a, b) => a !== 0 && b !== 0 ? 1 : 0
        );
    }

    // Tensor element-wise logical or
    logicalOr(other: TensorValue | Tensor): Tensor {
        return this.elementWiseABDAG(
            other,
            (a, b) => a !== 0 || b !== 0 ? 1 : 0
        );
    }

    // Tensor element-wise logical xor
    logicalXor(other: TensorValue | Tensor): Tensor {
        return this.elementWiseABDAG(
            other,
            (a, b) => (a !== 0) !== (b !== 0) ? 1 : 0
        );
    }

    // Tensor element-wise logical not
    logicalNot(): Tensor {
        return this.elementWiseSelfDAG(
            (a) => a === 0 ? 1 : 0
        );
    }

    // Tensor element-wise bitwise and
    bitwiseAnd(other: TensorValue | Tensor): Tensor {
        return this.elementWiseABDAG(
            other,
            (a, b) => a & b
        );
    }

    // Tensor element-wise bitwise or
    bitwiseOr(other: TensorValue | Tensor): Tensor {
        return this.elementWiseABDAG(
            other,
            (a, b) => a | b
        );
    }

    // Tensor element-wise bitwise xor
    bitwiseXor(other: TensorValue | Tensor): Tensor {
        return this.elementWiseABDAG(
            other,
            (a, b) => a ^ b
        );
    }

    // Tensor element-wise bitwise not
    bitwiseNot(): Tensor {
        return this.elementWiseSelfDAG(
            (a) => ~a
        );
    }

    // Tensor element-wise left shift
    bitwiseLeftShift(other: TensorValue | Tensor): Tensor {
        return this.elementWiseABDAG(
            other,
            (a, b) => a << b
        );
    }

    // Tensor element-wise right shift
    bitwiseRightShift(other: TensorValue | Tensor): Tensor {
        return this.elementWiseABDAG(
            other,
            (a, b) => a >> b
        );
    }

    // Tensor element-wise negation
    neg(): Tensor {
        return this.elementWiseSelfDAG(
            (a) => -a,
            (self, outGrad) => outGrad.mul(-1)
        );
    }

    negative = this.neg;

    // Tensor element-wise reciprocal
    reciprocal(): Tensor {
        return this.elementWiseSelfDAG(
            (a) => 1 / a,
            (self, outGrad) => outGrad.mul(self.pow(-2).neg())
        );
    }

    // Tensor element-wise square
    square(): Tensor {
        return this.elementWiseSelfDAG(
            (a) => a * a,
            (self, outGrad) => outGrad.mul(self.mul(2))
        );
    }

    // Tensor element-wise absolute
    abs(): Tensor {
        return this.elementWiseSelfDAG(
            (a) => Math.abs(a),
            (self, outGrad) => outGrad.mul(self.sign())
        );
    }

    absolute = this.abs;

    // Tensor element-wise sign function
    sign(): Tensor {
        return this.elementWiseSelfDAG(
            (a) => Math.sign(a)
        );
    }

    // Tensor element-wise sin
    sin(): Tensor {
        return this.elementWiseSelfDAG(
            (a) => Math.sin(a),
            (self, outGrad) => outGrad.mul(self.cos())
        );
    }

    // Tensor element-wise cos
    cos(): Tensor {
        return this.elementWiseSelfDAG(
            (a) => Math.cos(a),
            (self, outGrad) => outGrad.mul(self.sin().neg())
        );
    }

    // Tensor element-wise tan
    tan(): Tensor {
        return this.elementWiseSelfDAG(
            (a) => Math.tan(a),
            (self, outGrad) => outGrad.mul(self.tan().square().add(1))
        );
    }

    // Tensor element-wise asin
    asin(): Tensor {
        return this.elementWiseSelfDAG(
            (a) => Math.asin(a),
            (self, outGrad) => outGrad.div(self.square().neg().add(1).sqrt())
        );
    }

    arcsin = this.asin;

    // Tensor element-wise acos
    acos(): Tensor {
        return this.elementWiseSelfDAG(
            (a) => Math.acos(a),
            (self, outGrad) => outGrad.div(self.square().neg().add(1).sqrt()).neg()
        );
    }

    arccos = this.acos;

    // Tensor element-wise atan
    atan(): Tensor {
        return this.elementWiseSelfDAG(
            (a) => Math.atan(a),
            (self, outGrad) => outGrad.div(self.square().add(1))
        );
    }

    arctan = this.atan;

    // Tensor element-wise atan2
    atan2(other: TensorValue | Tensor): Tensor {
        return this.elementWiseABDAG(
            other,
            (a, b) => Math.atan2(a, b),
            (self, other, outGrad) => outGrad.mul(other.div(self.square().add(other.square()))),
            (self, other, outGrad) => outGrad.mul(self.neg().div(self.square().add(other.square())))
        );
    }

    arctan2 = this.atan2;

    // Tensor element-wise sinh
    sinh(): Tensor {
        return this.elementWiseSelfDAG(
            (a) => Math.sinh(a),
            (self, outGrad) => outGrad.mul(self.cosh())
        );
    }

    // Tensor element-wise cosh
    cosh(): Tensor {
        return this.elementWiseSelfDAG(
            (a) => Math.cosh(a),
            (self, outGrad) => outGrad.mul(self.sinh())
        );
    }

    // Tensor element-wise asinh
    asinh(): Tensor {
        return this.elementWiseSelfDAG(
            (a) => Math.asinh(a),
            (self, outGrad) => outGrad.div(self.square().add(1).sqrt())
        );
    }

    arcsinh = this.asinh;

    // Tensor element-wise acosh
    acosh(): Tensor {
        return this.elementWiseSelfDAG(
            (a) => Math.acosh(a),
            (self, outGrad) => outGrad.div(self.add(1).sqrt().mul(self.sub(1).sqrt()))
        );
    }

    arccosh = this.acosh;

    // Tensor element-wise atanh
    atanh(): Tensor {
        return this.elementWiseSelfDAG(
            (a) => Math.atanh(a),
            (self, outGrad) => outGrad.div(self.square().neg().add(1))
        );
    }

    arctanh = this.atanh;

    // Tensor element-wise degree to radian
    deg2rad(): Tensor {
        return this.elementWiseSelfDAG(
            (a) => a * (Math.PI / 180),
            (self, outGrad) => outGrad.mul(Math.PI / 180)
        );
    }

    // Tensor element-wise radian to degree
    rad2deg(): Tensor {
        return this.elementWiseSelfDAG(
            (a) => a / (Math.PI / 180),
            (self, outGrad) => outGrad.div(Math.PI / 180)
        );
    }

    // Tensor element-wise square root
    sqrt(): Tensor {
        return this.elementWiseSelfDAG(
            (a) => Math.sqrt(a),
            (self, outGrad) => outGrad.div(self.sqrt().mul(2))
        );
    }

    // Tensor element-wise reciprocal of square root
    rsqrt(): Tensor {
        return this.elementWiseSelfDAG(
            (a) => 1 / Math.sqrt(a),
            (self, outGrad) => outGrad.mul(self.pow(-1.5).mul(-0.5))
        );
    }

    // Tensor element-wise e^x
    exp(): Tensor {
        return this.elementWiseSelfDAG(
            (a) => Math.exp(a),
            (self, outGrad) => outGrad.mul(self.exp())
        );
    }

    // Tensor element-wise 2^x
    exp2(): Tensor {
        return this.elementWiseSelfDAG(
            (a) => 2 ** a,
            (self, outGrad) => outGrad.mul(self.exp2().mul(Math.log(2)))
        );
    }

    // Tensor element-wise e^x - 1
    expm1(): Tensor {
        return this.elementWiseSelfDAG(
            (a) => Math.expm1(a),
            (self, outGrad) => outGrad.mul(self.exp())
        );
    }

    // Tensor element-wise natural log
    log(): Tensor {
        return this.elementWiseSelfDAG(
            (a) => Math.log(a),
            (self, outGrad) => outGrad.div(self)
        );
    }

    // Tensor element-wise log2
    log2(): Tensor {
        return this.elementWiseSelfDAG(
            (a) => Math.log2(a),
            (self, outGrad) => outGrad.div(self.mul(Math.log(2)))
        );
    }

    // Tensor element-wise log10
    log10(): Tensor {
        return this.elementWiseSelfDAG(
            (a) => Math.log10(a),
            (self, outGrad) => outGrad.div(self.mul(Math.log(10)))
        );
    }

    // Tensor element-wise log(1+x)
    log1p(): Tensor {
        return this.elementWiseSelfDAG(
            (a) => Math.log1p(a),
            (self, outGrad) => outGrad.div(self.add(1))
        );
    }

    // Tensor element-wise relu
    relu(): Tensor {
        return this.elementWiseSelfDAG(
            (a) => Math.max(a, 0),
            (self, outGrad) => outGrad.mul(self.gt(0))
        );
    }

    // Tensor element-wise relu6
    relu6(): Tensor {
        return this.clamp(0, 6);
    }

    // Tensor element-wise leaky relu
    leakyRelu(negativeSlope = 0.01): Tensor {
        return this.elementWiseSelfDAG(
            (a) => Math.max(a, 0) + negativeSlope * Math.min(a, 0),
            (self, outGrad) => {
                return outGrad.mul(self.gt(0).add(self.le(0).mul(negativeSlope)));
            }
        );
    }

    // Tensor element-wise elu
    elu(alpha = 1): Tensor {
        return this.elementWiseSelfDAG(
            (a) => a > 0 ? a : alpha * (Math.expm1(a)),
            (self, outGrad) => {
                return outGrad.mul(self.gt(0).add(self.le(0).mul(self.exp().mul(alpha))));
            }
        );
    }

    // Tensor element-wise selu
    selu(): Tensor {
        const alpha = 1.6732632423543772848170429916717;
        const scale = 1.0507009873554804934193349852946;

        return this.elementWiseSelfDAG(
            (a) => scale * (a >= 0 ? a : alpha * Math.expm1(a)),
            (self, outGrad) => {
                return outGrad.mul(self.gt(0).mul(scale).add(self.le(0).mul(self.exp().mul(alpha * scale))));
            }
        );
    }

    // Tensor element-wise celu
    celu(alpha = 1): Tensor {
        return this.elementWiseSelfDAG(
            (a) => a >= 0 ? a : alpha * (Math.expm1(a / alpha)),
            (self, outGrad) => {
                return outGrad.mul(self.gt(0).add(self.le(0).mul(self.div(alpha).exp())));
            }
        );
    }

    // Tensor element-wise sigmoid
    sigmoid(): Tensor {
        return this.elementWiseSelfDAG(
            (a) => 1 / (1 + Math.exp(-a)),
            (self, outGrad) => {
                const sig = self.sigmoid();
                return outGrad.mul(sig).mul(sig.neg().add(1));
            }
        );
    }

    // Tensor element-wise hardsigmoid
    hardsigmoid(): Tensor {
        return this.add(3).relu6().div(6);
    }

    // Tensor element-wise tanh
    tanh(): Tensor {
        return this.elementWiseSelfDAG(
            (a) => Math.tanh(a),
            (self, outGrad) => outGrad.mul(self.tanh().square().neg().add(1))
        );
    }

    // Tensor element-wise hardtanh
    hardtanh(min = -1, max = 1): Tensor {
        return this.clamp(min, max);
    }

    // Tensor element-wise softplus
    softplus(): Tensor {
        return this.elementWiseSelfDAG(
            (a) => a > 20 ? a : Math.log1p(Math.exp(a)),
            (self, outGrad) => outGrad.mul(self.sigmoid())
        );
    }

    // Tensor element-wise softsign
    softsign(): Tensor {
        return this.elementWiseSelfDAG(
            (a) => a / (1 + Math.abs(a)),
            (self, outGrad) => outGrad.div(self.abs().add(1).square())
        );
    }

    // Tensor element-wise silu (swish)
    silu(): Tensor {
        return this.elementWiseSelfDAG(
            (a) => a / (1 + Math.exp(-a)),
            (self, outGrad) => {
                const sig = self.sigmoid();
                return outGrad.mul(sig.add(self.mul(sig).mul(sig.neg().add(1))));
            }
        );
    }

    swish = this.silu;

    // Tensor element-wise hardswish
    hardswish(): Tensor {
        return this.mul(this.add(3).relu6().div(6));
    }

    // Tensor element-wise mish
    mish(): Tensor {
        return this.elementWiseSelfDAG(
            (a) => a * Math.tanh(Math.log1p(Math.exp(a))),
            (self, outGrad) => {
                const tanhSoftPlus = self.exp().add(1).log().tanh();

                // tanh(softplus(x)) + x * (1 - tanh^2(softplus(x))) * sigmoid(x)
                const derivative = tanhSoftPlus.add(
                    self.mul(tanhSoftPlus.square().neg().add(1)).mul(self.sigmoid())
                );

                return outGrad.mul(derivative);
            }
        );
    }

    // Tensor element-wise gelu
    gelu(approximate: string = "none"): Tensor {
        if (approximate === "none") {
            return this.elementWiseSelfDAG(
                (a) => 0.5 * a * (1 + erf(a / Math.sqrt(2))),
                (self, outGrad) => {
                    const sqrt2 = Math.sqrt(2);
                    const sqrt2OverPi = Math.sqrt(2 / Math.PI);

                    const xOverSqrt2 = self.div(sqrt2);
                    const erfVal = xOverSqrt2.erf();
                    const phi = xOverSqrt2.square().neg().exp().div(Math.sqrt(2 * Math.PI));

                    const derivative = erfVal.add(1).mul(0.5).add(self.mul(phi));
                    return outGrad.mul(derivative);
                }
            );
        } else if (approximate === "tanh") {
            return this.elementWiseSelfDAG(
                (a) => 0.5 * a * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (a + 0.044715 * a * a * a))),
                (self, outGrad) => {
                    const sqrt2OverPi = Math.sqrt(2 / Math.PI);
                    const c = 0.044715;

                    const tanhArg = self.add(self.pow(3).mul(c)).mul(sqrt2OverPi);
                    const tanhVal = tanhArg.tanh();
                    const sechSquared = tanhVal.square().neg().add(1);

                    const term1 = tanhVal.add(1).mul(0.5);
                    const term2 = self.mul(sechSquared).mul(sqrt2OverPi).mul(
                        self.square().mul(c * 3).add(1)
                    ).mul(0.5);

                    const derivative = term1.add(term2);
                    return outGrad.mul(derivative);
                }
            );
        }

        throw new Error("Specified approximation does not exist");
    }

    // Tensor element-wise maximum
    maximum(other: TensorValue | Tensor): Tensor {
        return this.elementWiseABDAG(
            other,
            (a, b) => Math.max(a, b),
            (self, other, outGrad) => outGrad.mul(self.gt(other).add(self.eq(other).mul(0.5))),
            (self, other, outGrad) => outGrad.mul(other.gt(self).add(other.eq(self).mul(0.5)))
        );
    }

    // Tensor element-wise minimum
    minimum(other: TensorValue | Tensor): Tensor {
        return this.elementWiseABDAG(
            other,
            (a, b) => Math.min(a, b),
            (self, other, outGrad) => outGrad.mul(self.lt(other).add(self.eq(other).mul(0.5))),
            (self, other, outGrad) => outGrad.mul(other.lt(self).add(other.eq(self).mul(0.5)))
        );
    }

    // Tensor element-wise copysign
    copysign(other: TensorValue | Tensor): Tensor {
        return this.elementWiseABDAG(
            other,
            (a, b) => Math.abs(a) * (Object.is(b, -0) || b < 0 ? -1 : 1),
            (self, other, outGrad) => outGrad.mul(self.sign().mul(other.sign())),
            (self, other, outGrad) => new Tensor(0)
        );
    }

    // Tensor element-wise round
    round(): Tensor {
        return this.elementWiseSelfDAG(
            (a) => Math.round(a)
        );
    }

    // Tensor element-wise floor
    floor(): Tensor {
        return this.elementWiseSelfDAG(
            (a) => Math.floor(a)
        );
    }

    // Tensor element-wise ceil
    ceil(): Tensor {
        return this.elementWiseSelfDAG(
            (a) => Math.ceil(a)
        );
    }

    // Tensor element-wise truncation
    trunc(): Tensor {
        return this.elementWiseSelfDAG(
            (a) => Math.trunc(a)
        );
    }

    fix = this.trunc;

    // Tensor element-wise fraction portion
    frac(): Tensor {
        return this.elementWiseSelfDAG(
            (a) => a - Math.trunc(a),
            (self, outGrad) => outGrad
        );
    }

    // Tensor element-wise clip and clamp
    clip(min: number, max: number): Tensor {
        return this.elementWiseSelfDAG(
            (a) => Math.max(min, Math.min(max, a)),
            (self, outGrad) => outGrad.mul(self.ge(min).mul(self.le(max)))
        );
    }

    clamp = this.clip;

    // Tensor element-wise error function
    erf(): Tensor {
        return this.elementWiseSelfDAG(
            (a) => erf(a),
            (self, outGrad) => outGrad.mul(self.square().neg().exp().mul(2 / Math.sqrt(Math.PI)))
        );
    }

    // Tensor element-wise complementary error function
    erfc(): Tensor {
        return this.elementWiseSelfDAG(
            (a) => erfc(a),
            (self, outGrad) => outGrad.mul(self.square().neg().exp().mul(2 / Math.sqrt(Math.PI)).neg())
        );
    }

    // Tensor element-wise inverse error function
    erfinv(): Tensor {
        return this.elementWiseSelfDAG(
            (a) => erfinv(a),
            (self, outGrad) => outGrad.mul(self.erfinv().square().exp().mul(Math.sqrt(Math.PI) / 2))
        );
    }

    // 1D tensor dot product
    dot(other: TensorValue | Tensor): Tensor {
        other = this.handleOther(other);

        // Verify 1D shape
        if (this.shape.length !== 1 || other.shape.length !== 1) {
            throw new Error("Inputs are not 1D tensors");
        }

        return this.mul(other).sum();
    }

    // Matmul kernel util
    static matmulKernel(
        a: MemoryBuffer, aOffset: number, aRowStride: number, aColStride: number,
        b: MemoryBuffer, bOffset: number, bRowStride: number, bColStride: number,
        c: MemoryBuffer, cOffset: number,
        rows: number, inner: number, cols: number
    ): void {
        const blockRows = 32;

        if (bRowStride === 1 && bColStride !== 1) {
            // B is stored column by column (like the transposed weight in linear) - every output is a
            // dot product of a row of A and a column of B, and the column is consecutive in memory
            for (let rowStart = 0; rowStart < rows; rowStart += blockRows) {
                const rowEnd = Math.min(rows, rowStart + blockRows);

                for (let j = 0; j < cols; j++) {
                    const bColOffset = bOffset + j * bColStride;

                    for (let i = rowStart; i < rowEnd; i++) {
                        const aRowOffset = aOffset + i * aRowStride;
                        let sum = 0;

                        for (let k = 0; k < inner; k++) {
                            sum += a[aRowOffset + k * aColStride] * b[bColOffset + k];
                        }

                        c[cOffset + i * cols + j] += sum;
                    }
                }
            }
        } else {
            // Otherwise add A[i][k] * (row k of B) into row i of C, which walks rows of B and C in order
            for (let rowStart = 0; rowStart < rows; rowStart += blockRows) {
                const rowEnd = Math.min(rows, rowStart + blockRows);

                for (let k = 0; k < inner; k++) {
                    const bRowOffset = bOffset + k * bRowStride;

                    for (let i = rowStart; i < rowEnd; i++) {
                        const aVal = a[aOffset + i * aRowStride + k * aColStride];
                        const cRowOffset = cOffset + i * cols;

                        for (let j = 0; j < cols; j++) {
                            c[cRowOffset + j] += aVal * b[bRowOffset + j * bColStride];
                        }
                    }
                }
            }
        }
    }

    // Matrix multiplication
    mm(other: TensorValue | Tensor): Tensor {
        other = this.handleOther(other);

        // Verify 2D shape
        if (this.shape.length !== 2 || other.shape.length !== 2) {
            throw new Error("Inputs are not matrices");
        }

        // Simple matrix multiplication
        const matA = this.value;
        const matB = other.value;
        const matAStrides = this.strides;
        const matBStrides = other.strides;
        const matARows = this.shape[0];
        const matACols = this.shape[1];
        const matBRows = other.shape[0];
        const matBCols = other.shape[1];

        if (matACols !== matBRows) throw new Error("Invalid matrices shape for multiplication");

        const matCDtype = Tensor.getResultDtype(this.dtype, other.dtype);
        const matCSize = matARows * matBCols;
        const matC = new TypedArray[matCDtype](matCSize).fill(0);

        Tensor.matmulKernel(
            matA, this.offset, matAStrides[0], matAStrides[1],
            matB, other.offset, matBStrides[0], matBStrides[1],
            matC, 0,
            matARows, matACols, matBCols
        );

        const out = new Tensor(matC, {
            shape: [matARows, matBCols],
            strides: [matBCols, 1],
            offset: 0,
            numel: matCSize,
            device: this.device,
            dtype: matCDtype
        });

        if (this.requiresGrad) {
            out.requiresGrad = true;
            out.children.push(this);
        }

        if (other.requiresGrad) {
            out.requiresGrad = true;
            out.children.push(other);
        }

        if (out.requiresGrad) {
            out.gradFn = () => {
                const outGrad = (out.grad as Tensor);
                const selfWithGrad = Tensor.createGraph ? this : this.detach();
                const otherWithGrad = Tensor.createGraph ? other : other.detach();

                if (this.requiresGrad) Tensor.addGrad(this, outGrad.mm(otherWithGrad.t()));
                if (other.requiresGrad) Tensor.addGrad(other, selfWithGrad.t().mm(outGrad));
            };
        }

        return out;
    }

    // Batched 3D tensor matmul
    bmm(other: TensorValue | Tensor): Tensor {
        other = this.handleOther(other);

        // Verify 3D shape
        if (this.shape.length !== 3 || other.shape.length !== 3 || this.shape[0] !== other.shape[0]) {
            throw new Error("Inputs are not 3D tensors with the same first dim size");
        }

        // Simple matrix multiplication
        const batchA = this.value;
        const batchB = other.value;
        const batchAStrides = this.strides;
        const batchBStrides = other.strides;
        const batchSize = this.shape[0];
        const batchARows = this.shape[1];
        const batchACols = this.shape[2];
        const batchBRows = other.shape[1];
        const batchBCols = other.shape[2];

        if (batchACols !== batchBRows) throw new Error("Invalid matrices shape for multiplication");

        const batchCDtype = Tensor.getResultDtype(this.dtype, other.dtype);
        const matrixSize = batchARows * batchBCols;
        const batchCSize = batchSize * matrixSize;
        const batchC = new TypedArray[batchCDtype](batchCSize).fill(0);

        for (let q = 0; q < batchSize; q++) {
            const aQOffset = q * batchAStrides[0] + this.offset;
            const bQOffset = q * batchBStrides[0] + other.offset;
            const cQOffset = q * matrixSize;

            Tensor.matmulKernel(
                batchA, aQOffset, batchAStrides[1], batchAStrides[2],
                batchB, bQOffset, batchBStrides[1], batchBStrides[2],
                batchC, cQOffset,
                batchARows, batchACols, batchBCols
            );
        }

        const out = new Tensor(batchC, {
            shape: [batchSize, batchARows, batchBCols],
            strides: [matrixSize, batchBCols, 1],
            offset: 0,
            numel: batchCSize,
            device: this.device,
            dtype: batchCDtype
        });

        if (this.requiresGrad) {
            out.requiresGrad = true;
            out.children.push(this);
        }

        if (other.requiresGrad) {
            out.requiresGrad = true;
            out.children.push(other);
        }

        if (out.requiresGrad) {
            out.gradFn = () => {
                const outGrad = (out.grad as Tensor);
                const selfWithGrad = Tensor.createGraph ? this : this.detach();
                const otherWithGrad = Tensor.createGraph ? other : other.detach();

                if (this.requiresGrad) Tensor.addGrad(this, outGrad.bmm(otherWithGrad.transpose(1, 2)));
                if (other.requiresGrad) Tensor.addGrad(other, selfWithGrad.transpose(1, 2).bmm(outGrad));
            };
        }

        return out;
    }

    // Convert right-side 1D tensor to a vector (nx1 tensor) to do matmul
    mv(other: TensorValue | Tensor): Tensor {
        other = this.handleOther(other);

        // Verify 2D shape
        if (this.shape.length !== 2 || other.shape.length !== 1) {
            throw new Error("Input is not a 2D and 1D tensor pair");
        }

        return this.mm(other.unsqueeze(1)).squeeze(1);
    }

    // General matrix multiplication with different shapes
    matmul(other: TensorValue | Tensor): Tensor {
        other = this.handleOther(other);

        const isThis1D = this.shape.length === 1;
        const isOther1D = other.shape.length === 1;

        if (isThis1D && isOther1D) {
            return this.dot(other);
        } else if (isThis1D && other.shape.length === 2) {
            return this.unsqueeze(0).mm(other).squeeze(0);
        } else if (this.shape.length === 2 && isOther1D) {
            return this.mv(other);
        } else if (this.shape.length === 2 && other.shape.length === 2) {
            return this.mm(other);
        } else if (
            (this.shape.length > 0 && other.shape.length >= 2) ||
            (this.shape.length >= 2 && other.shape.length > 0)
        ) {
            // Append/prepend dims if needed
            const self = isThis1D ? this.unsqueeze(0) : this;
            other = isOther1D ? other.unsqueeze(1) : other;

            // Padding
            const [selfStrides, otherStrides, selfShape, otherShape] = Tensor.padShape(self.strides, other.strides, self.shape, other.shape);
            const lastDim = selfShape.length - 1;

            // Prepare data for broadcasting
            const batchA = self.value;
            const batchB = other.value;
            const batchARows = selfShape[lastDim - 1];
            const batchACols = selfShape[lastDim];
            const batchBRows = otherShape[lastDim - 1];
            const batchBCols = otherShape[lastDim];

            // Verify if can do matmul
            if (batchACols !== batchBRows) throw new Error("Invalid matrices shape for multiplication");

            // Prepare shape, strides, size info, but more importantly the offset-related data to loop through the outer, non-matrix dims
            // Self and other's offset data
            const selfOffsetShape = selfShape.slice(0, -2);
            const otherOffsetShape = otherShape.slice(0, -2);
            const selfOffsetStrides = selfStrides.slice(0, -2);
            const otherOffsetStrides = otherStrides.slice(0, -2);
            // Base offset data
            const offsetShape = Tensor.broadcastShapes(selfOffsetShape, otherOffsetShape);
            const offsetSize = Tensor.shapeToSize(offsetShape);
            const offsetStrides = Tensor.getStrides(offsetShape);
            // Output shape, strides, size, value
            const outputDtype = Tensor.getResultDtype(this.dtype, other.dtype);
            const outputShape = [...offsetShape, batchARows, batchBCols];
            const outputStrides = Tensor.getStrides(outputShape);
            const outputSize = Tensor.shapeToSize(outputShape);
            const outputValue = new TypedArray[outputDtype](outputSize).fill(0);
            const outputOffsetStrides = outputStrides.slice(0, -2);

            // Loop through outer dims and do matmul on two outer-most dims
            const selfRowStride = selfStrides[lastDim - 1];
            const selfColStride = selfStrides[lastDim];
            const otherRowStride = otherStrides[lastDim - 1];
            const otherColStride = otherStrides[lastDim];

            for (let index = 0; index < offsetSize; index++) {
                const coords = Tensor.indexToCoords(index, offsetStrides);
                const outBatchOffset = Tensor.coordsToIndex(coords, outputOffsetStrides);
                const selfBatchOffset = Tensor.coordsToUnbroadcastedIndex(coords, selfOffsetShape, selfOffsetStrides) + this.offset;
                const otherBatchOffset = Tensor.coordsToUnbroadcastedIndex(coords, otherOffsetShape, otherOffsetStrides) + other.offset;

                Tensor.matmulKernel(
                    batchA, selfBatchOffset, selfRowStride, selfColStride,
                    batchB, otherBatchOffset, otherRowStride, otherColStride,
                    outputValue, outBatchOffset,
                    batchARows, batchACols, batchBCols
                );
            }

            const out = new Tensor(outputValue, {
                shape: outputShape,
                strides: outputStrides,
                offset: 0,
                numel: outputSize,
                device: this.device,
                dtype: outputDtype
            });

            if (this.requiresGrad) {
                out.requiresGrad = true;
                out.children.push(this);
            }

            if (other.requiresGrad) {
                out.requiresGrad = true;
                out.children.push(other);
            }

            if (out.requiresGrad) {
                out.gradFn = () => {
                    other = other as Tensor;
                    const outGrad = (out.grad as Tensor);
                    const selfWithGrad = Tensor.createGraph ? self : self.detach();
                    const otherWithGrad = Tensor.createGraph ? other : other.detach();

                    if (this.requiresGrad) Tensor.addGrad(this, outGrad.matmul(otherWithGrad.transpose(-2, -1)));
                    if (other.requiresGrad) Tensor.addGrad(other, selfWithGrad.transpose(-2, -1).matmul(outGrad));
                };
            }

            // Drop the dim added for a 1D operand, like torch.matmul
            if (isOther1D) return out.squeeze(-1);
            if (isThis1D) return out.squeeze(-2);

            return out;
        }

        throw new Error(`Shapes [${this.shape}] and [${other.shape}] are not supported`);
    }

    // General tensor dot product
    tensordot(other: TensorValue | Tensor, axes: number | [number, number] | [number[], number[]] = 2): Tensor {
        other = this.handleOther(other);

        let axesA, axesB;

        // If axes is a number
        if (typeof axes === "number") {
            axesA = new Array(axes);
            axesB = new Array(axes);
            for (let i = 0; i < axes; i++) {
                axesA[i] = this.shape.length - axes + i;
                axesB[i] = i;
            }
        }
        // If axes is a pair of numbers or a pair of axes
        else {
            // axes is [axesA, axesB]
            [axesA, axesB] = axes;

            // Convert single numbers to arrays
            if (typeof axesA === "number") axesA = [axesA];
            if (typeof axesB === "number") axesB = [axesB];
        }

        // Normalize axes
        axesA = Tensor.normalizeDims(axesA, this.shape.length);
        axesB = Tensor.normalizeDims(axesB, other.shape.length);

        // Validate axes
        if (axesA.length !== axesB.length) {
            throw new Error("Number of axes to contract must be the same for both tensors");
        }

        // Validate dimensions match
        for (let i = 0; i < axesA.length; i++) {
            if (this.shape[axesA[i]] !== other.shape[axesB[i]]) {
                throw new Error(
                    `Dimension mismatch: a.shape[${axesA[i]}]=${this.shape[axesA[i]]} ` +
                    `!= b.shape[${axesB[i]}]=${other.shape[axesB[i]]}`
                );
            }
        }

        // Identify free (non-contracted) axes
        const freeA = [];
        for (let i = 0; i < this.shape.length; i++) {
            if (!axesA.includes(i)) {
                freeA.push(i);
            }
        }

        const freeB = [];
        for (let i = 0; i < other.shape.length; i++) {
            if (!axesB.includes(i)) {
                freeB.push(i);
            }
        }

        // Permute a to move contracted axes to the end: [free_a, contract_a]
        const aPermuted = this.permute([...freeA, ...axesA]);
        // Permute b to move contracted axes to the beginning: [contract_b, free_b]
        const bPermuted = other.permute([...axesB, ...freeB]);

        // Reshape a to 2D matrix
        // Shape: [product of free_a dims, product of contract_a dims]
        const freeASize = freeA.reduce((prod, axis) => prod * this.shape[axis], 1);
        const contractASize = axesA.reduce((prod, axis) => prod * this.shape[axis], 1);
        const aReshaped = aPermuted.reshape([freeASize, contractASize]);
        // Reshape b to 2D matrix
        // Shape: [product of contract_b dims, product of free_b dims]
        const contractBSize = axesB.reduce((prod, axis) => prod * other.shape[axis], 1);
        const freeBSize = freeB.reduce((prod, axis) => prod * other.shape[axis], 1);
        const bReshaped = bPermuted.reshape([contractBSize, freeBSize]);

        // Use normal matmul, result shape: [freeASize, freeBSize]
        const result2D = aReshaped.matmul(bReshaped);

        // Reshape result back to proper n-dimensional form
        // Final shape: [free_a_dims..., free_b_dims...]
        const finalShape = [
            ...freeA.map(i => this.shape[i]),
            ...freeB.map(i => other.shape[i])
        ];

        return result2D.reshape(finalShape);
    }

    // 2D convolution
    conv2d(
        weight: Tensor | TensorValue,
        bias?: Tensor | TensorValue,
        stride: number | [number, number] = 1,
        padding: number | [number, number] = 0,
        dilation: number | [number, number] = 1,
        groups = 1
    ): Tensor {
        weight = this.handleOther(weight);

        const [sH, sW] = Array.isArray(stride) ? stride : [stride, stride];
        const [pH, pW] = Array.isArray(padding) ? padding : [padding, padding];
        const [dH, dW] = Array.isArray(dilation) ? dilation : [dilation, dilation];

        const [N, Cin, H, W] = this.shape;
        const [Cout, CinPerGroup, kH, kW] = weight.shape;

        // Pad input
        let x = (pH > 0 || pW > 0) ? this.pad([pW, pW, pH, pH]) : this;

        const Hp = H + 2 * pH;
        const Wp = W + 2 * pW;
        const Hout = Math.floor((Hp - dH * (kH - 1) - 1) / sH + 1);
        const Wout = Math.floor((Wp - dW * (kW - 1) - 1) / sW + 1);

        // Unfold H with a window large enough to cover the dilated kernel extent,
        // then slice every dH-th position to realise the dilation holes.
        // x: [N, Cin, Hp, Wp]
        //   -> unfold(2, dH*(kH-1)+1, sH)
        //   -> [N, Cin, Hout, Wp, dH*(kH-1)+1]
        //   -> slice step dH on last dim
        //   -> [N, Cin, Hout, Wp, kH]
        const dilKH = dH * (kH - 1) + 1;
        x = x.unfold(2, dilKH, sH);
        if (dH > 1) x = x.slice([[0, N], [0, Cin], [0, Hout], [0, Wp], [0, dilKH, dH]]);

        // Unfold W
        // x: [N, Cin, Hout, Wp, kH]
        //   -> unfold(3, dW*(kW-1)+1, sW)
        //   -> [N, Cin, Hout, Wout, kH, dW*(kW-1)+1]
        //   -> slice step dW on last dim
        //   -> [N, Cin, Hout, Wout, kH, kW]
        const dilKW = dW * (kW - 1) + 1;
        x = x.unfold(3, dilKW, sW);
        if (dW > 1) x = x.slice([[0, N], [0, Cin], [0, Hout], [0, Wout], [0, kH], [0, dilKW, dW]]);

        // Reshape patches to [N, Hout*Wout, Cin*kH*kW]
        // permute [0,2,3,1,4,5] -> [N, Hout, Wout, Cin, kH, kW]
        // then reshape merges the spatial and channel-kernel dims.
        // reshape() forces contiguity internally so no explicit .contiguous() needed.
        x = x.permute([0, 2, 3, 1, 4, 5]).reshape([N, Hout * Wout, Cin * kH * kW]);

        // Matmul with weight
        // weight: [Cout, CinPerGroup, kH, kW] -> [Cout, CinPerGroup*kH*kW]
        const w = weight.reshape([Cout, CinPerGroup * kH * kW]);
        let out;

        if (groups === 1) {
            // x: [N, Hout*Wout, Cin*kH*kW]  @  w.t(): [Cin*kH*kW, Cout]
            // -> [N, Hout*Wout, Cout]
            out = x.matmul(w.t());
        } else {
            // Each group handles Cin/groups input channels and Cout/groups output channels.
            // chunk(groups, 2) splits the Cin*kH*kW axis into groups equal slices,
            // each of size CinPerGroup*kH*kW - valid because reshape laid Cin outermost.
            const patchChunks = x.chunk(groups, 2); // Tensor[groups], each [N, Hout*Wout, CinPerGroup*kH*kW]
            const weightChunks = w.chunk(groups, 0); // Tensor[groups], each [Cout/groups, CinPerGroup*kH*kW]

            const groupOuts = patchChunks.map((patch, i) =>
                patch.matmul(weightChunks[i].t())    // [N, Hout*Wout, Cout/groups]
            );

            // Cat all group outputs along the channel axis (dim 2)
            out = groupOuts.reduce((acc, g) => acc.cat(g, 2)); // [N, Hout*Wout, Cout]
        }

        // Restore [N, Cout, Hout, Wout]
        out = out.permute([0, 2, 1]).reshape([N, Cout, Hout, Wout]);

        // Bias
        if (bias) {
            out = out.add(this.handleOther(bias).reshape([1, Cout, 1, 1]));
        }

        return out;
    }

    // Conditionally select elements from x and y
    where(x: Tensor | TensorValue, y: Tensor | TensorValue) {
        x = this.handleOther(x);
        y = this.handleOther(y);

        return x.maskedFill(this.eq(0), 0).add(y.maskedFill(this.ne(0), 0));
    }

    // Dropout
    dropout(rate: number): Tensor {
        if (!Tensor.training || rate === 0) return this;

        if (rate === 1) return this.mul(0);

        const keepRate = 1 - rate;
        const uniform = Tensor.randLike(this);
        const mask = uniform.lt(keepRate);

        return this.mul(mask).div(keepRate);
    }

    // Get the upper triangular part with respect to main diagonal
    triu(diagonal = 0): Tensor {
        if (this.shape.length < 2) {
            throw new Error("triu requires at least 2 dimensions");
        }

        const maskShape = this.shape.slice(-2);
        const maskStrides = Tensor.getStrides(maskShape);
        const maskSize = Tensor.shapeToSize(maskShape);
        const maskValue = new TypedArray[this.dtype](maskSize).fill(1);

        const [rows, cols] = maskShape;

        for (let i = 0; i < rows; i++) {
            const maxJ = Math.min(cols, i + diagonal);
            for (let j = 0; j < maxJ; j++) {
                maskValue[i * maskStrides[0] + j * maskStrides[1]] = 0;
            }
        }

        const mask = new Tensor(maskValue, {
            shape: maskShape,
            strides: maskStrides,
            offset: 0,
            numel: maskSize,
            device: this.device,
            dtype: this.dtype
        });

        return this.maskedFill(mask.eq(0), 0);
    }

    // Get the lower triangular part with respect to main diagonal
    tril(diagonal = 0): Tensor {
        if (this.shape.length < 2) {
            throw new Error("triu requires at least 2 dimensions");
        }

        const maskShape = this.shape.slice(-2);
        const maskStrides = Tensor.getStrides(maskShape);
        const maskSize = Tensor.shapeToSize(maskShape);
        const maskValue = new TypedArray[this.dtype](maskSize).fill(0);

        const [rows, cols] = maskShape;

        for (let i = 0; i < rows; i++) {
            const maxJ = Math.min(cols, i + diagonal + 1);
            for (let j = 0; j < maxJ; j++) {
                maskValue[i * maskStrides[0] + j * maskStrides[1]] = 1;
            }
        }

        const mask = new Tensor(maskValue, {
            shape: maskShape,
            strides: maskStrides,
            offset: 0,
            numel: maskSize,
            device: this.device,
            dtype: this.dtype
        });

        return this.maskedFill(mask.eq(0), 0);
    }

    // Fill specific positions of this tensor with a value through a mask
    maskedFill(mask: Tensor | TensorValue, value: number): Tensor {
        return this.elementWiseABDAG(
            mask,
            (a, m) => m !== 0 ? value : a,
            (self, mask, outGrad) => outGrad.mul(mask.eq(0))
        );
    }

    // Multinomial sampling
    multinomial(numSamples: number, replacement = false): Tensor {
        // Validate input dimensions (1D or 2D only)
        if (this.shape.length === 0 || this.shape.length > 2) {
            throw new Error("multinomial only supports 1D or 2D probability tensors");
        }

        const is1D = this.shape.length === 1;
        const numDist = is1D ? 1 : this.shape[0];
        const numCategories = is1D ? this.shape[0] : this.shape[1];

        // Validate numSamples
        if (numSamples <= 0) {
            throw new Error("Number of samples must be positive");
        }
        if (!replacement && numSamples > numCategories) {
            throw new Error(`Cannot sample ${numSamples} without replacement from ${numCategories} categories`);
        }

        // Make contiguous copy of probabilities
        const probsSize = this.numel;
        const probs = new TypedArray[this.dtype](probsSize);

        if (this.isContiguous()) {
            // Fast path: direct copy
            probs.set(this.value.subarray(this.offset, this.offset + probsSize));
        } else {
            // Slow path: coordinate conversion
            const defaultStrides = Tensor.getStrides(this.shape);
            for (let i = 0; i < probsSize; i++) {
                const coords = Tensor.indexToCoords(i, defaultStrides);
                const idx = Tensor.coordsToIndex(coords, this.strides);
                probs[i] = this.value[idx + this.offset];
            }
        }

        // Output setup
        const outputShape = is1D ? [numSamples] : [numDist, numSamples];
        const outputValue = new Int32Array(numDist * numSamples);

        // Sample from each distribution
        for (let dist = 0; dist < numDist; dist++) {
            const offset = dist * numCategories;

            // Extract this distribution's probabilities
            const distProbs = probs.slice(offset, offset + numCategories);

            // Validate and normalize
            let sum = 0;
            for (let i = 0; i < numCategories; i++) {
                if (distProbs[i] < 0) {
                    throw new Error("Probabilities cannot be negative");
                }
                sum += distProbs[i];
            }

            if (sum <= 0) {
                throw new Error("Probabilities must sum to a positive value");
            }

            // Normalize
            for (let i = 0; i < numCategories; i++) {
                distProbs[i] /= sum;
            }

            if (replacement) {
                // With replacement: use CDF for efficient sampling
                const cdf = new Array(numCategories);
                let cumSum = 0;

                for (let i = 0; i < numCategories; i++) {
                    cumSum += distProbs[i];
                    cdf[i] = cumSum;
                }

                cdf[numCategories - 1] = 1;

                for (let s = 0; s < numSamples; s++) {
                    const r = Math.random();

                    // Binary search for efficiency
                    let left = 0;
                    let right = numCategories - 1;
                    while (left < right) {
                        const mid = Math.floor((left + right) / 2);
                        if (r <= cdf[mid]) {
                            right = mid;
                        } else {
                            left = mid + 1;
                        }
                    }

                    outputValue[dist * numSamples + s] = left;
                }
            } else {
                // Without replacement: weighted sampling without replacement
                const available = Array.from({ length: numCategories }, (_, i) => ({
                    idx: i,
                    prob: distProbs[i]
                }));

                for (let s = 0; s < numSamples; s++) {
                    // Compute sum of remaining probabilities
                    let remainingSum = 0;
                    for (const item of available) {
                        remainingSum += item.prob;
                    }

                    // Sample from remaining
                    const r = Math.random() * remainingSum;
                    let cumSum = 0;
                    let selectedIdx = -1;

                    for (let i = 0; i < available.length; i++) {
                        cumSum += available[i].prob;
                        if (r <= cumSum) {
                            selectedIdx = i;
                            break;
                        }
                    }

                    // Handle floating point edge case
                    if (selectedIdx === -1) {
                        selectedIdx = available.length - 1;
                    }

                    // Store result and remove from available
                    outputValue[dist * numSamples + s] = available[selectedIdx].idx;
                    available.splice(selectedIdx, 1);
                }
            }
        }

        return new Tensor(outputValue, {
            shape: outputShape,
            strides: Tensor.getStrides(outputShape),
            offset: 0,
            numel: numDist * numSamples,
            device: this.device,
            dtype: "int32"
        });
    }

    // Functional linear projection
    linear(weight: Tensor | TensorValue, bias?: Tensor | TensorValue): Tensor {
        weight = this.handleOther(weight);

        let output = this.matmul(weight.transpose(-1, -2));

        if (bias) {
            bias = this.handleOther(bias);
            output = output.add(bias);
        }

        return output;
    }

    // Functional sequential chaining
    sequential(callables: Callable[]): Tensor {
        let res: Tensor = this;

        for (let index = 0; index < callables.length; index++) {
            const callable = callables[index];

            if (typeof callable === "function") {
                res = callable(res);
            } else if (typeof callable === "object" && typeof callable.forward === "function") {
                res = callable.forward(res);
            }
        }

        return res;
    }

    // Functional layer norm
    layerNorm(
        normalizedShape: number[],
        weight?: Tensor | TensorValue,
        bias?: Tensor | TensorValue,
        eps = 1e-05
    ): Tensor {
        // Normalize over the specified dimensions
        const normalizedDims = normalizedShape.length;
        const startDim = this.shape.length - normalizedDims;

        if (startDim < 0) {
            throw new Error("Input does not have enough dims to normalize");
        }

        const dims = [];

        for (let i = 0; i < normalizedDims; i++) {
            if (this.shape[startDim + i] !== normalizedShape[i]) {
                throw new Error(`Shape mismatch at dim ${startDim + i}: expected ${normalizedShape[i]}, got ${this.shape[startDim + i]}`);
            }

            dims.push(startDim + i);
        }

        const mean = this.mean(dims, true);
        const centered = this.sub(mean);
        const variance = centered.pow(2).mean(dims, true);
        let normalized = centered.div(variance.add(eps).sqrt());

        if (weight) {
            normalized = normalized.mul(weight);
        }

        if (bias) {
            normalized = normalized.add(bias);
        }

        return normalized;
    }

    // Functional RMS norm
    rmsNorm(
        normalizedShape: number[],
        weight?: Tensor | TensorValue,
        eps = 1e-5
    ) {
        // Normalize over the specified dimensions
        const normalizedDims = normalizedShape.length;
        const startDim = this.shape.length - normalizedDims;

        if (startDim < 0) {
            throw new Error("Input does not have enough dims to normalize");
        }

        const dims = [];

        for (let i = 0; i < normalizedDims; i++) {
            if (this.shape[startDim + i] !== normalizedShape[i]) {
                throw new Error(`Shape mismatch at dim ${startDim + i}: expected ${normalizedShape[i]}, got ${this.shape[startDim + i]}`);
            }

            dims.push(startDim + i);
        }

        let rms = this.square().mean(dims, true).add(eps).sqrt();
        let normalized = this.div(rms);

        if (weight) {
            normalized = normalized.mul(weight);
        }

        return normalized;
    }

    // Functional instance norm
    instanceNorm(
        weight?: Tensor | TensorValue,
        bias?: Tensor | TensorValue,
        eps = 1e-5
    ) {
        // Input should be at least 3D: [N, C, ...spatial dims]
        if (this.shape.length < 3) {
            throw new Error("InstanceNorm expects at least 3D input [N, C, ...spatial]");
        }

        // Normalize across spatial dimensions (all dims after channel dim)
        const dims = [];
        for (let i = 2; i < this.shape.length; i++) {
            dims.push(i);
        }

        const mean = this.mean(dims, true);
        const centered = this.sub(mean);
        const variance = centered.pow(2).mean(dims, true);
        let normalized = centered.div(variance.add(eps).sqrt());

        const numFeatures = this.shape[1];

        if (weight) {
            // Reshape weight to [1, C, 1, 1, ...] for broadcasting
            weight = this.handleOther(weight);
            const weightShape = [1, numFeatures, ...Array(this.shape.length - 2).fill(1)];
            const weightReshaped = weight.reshape(weightShape);
            normalized = normalized.mul(weightReshaped);
        }

        if (bias) {
            // Reshape bias to [1, C, 1, 1, ...] for broadcasting
            bias = this.handleOther(bias);
            const biasShape = [1, numFeatures, ...Array(this.shape.length - 2).fill(1)];
            const biasReshaped = bias.reshape(biasShape);
            normalized = normalized.add(biasReshaped);
        }

        return normalized;
    }

    // Functional group norm
    groupNorm(
        numGroups: number,
        weight?: Tensor | TensorValue,
        bias?: Tensor | TensorValue,
        eps = 1e-5
    ) {
        // Input should be at least 3D: [N, C, ...spatial dims]
        if (this.shape.length < 3) {
            throw new Error("GroupNorm expects at least 3D input [N, C, ...spatial]");
        }

        const N = this.shape[0];
        const C = this.shape[1];
        const spatialDims = this.shape.slice(2);
        const channelsPerGroup = C / numGroups;

        // Reshape: [N, C, ...spatial] -> [N, G, C//G, ...spatial]
        const reshapedInput = this.reshape([N, numGroups, channelsPerGroup, ...spatialDims]);

        // Normalize across (C//G, ...spatial) dimensions for each group
        // That's dims [2, 3, 4, ...] in the reshaped tensor
        const dims = [];
        for (let i = 2; i < reshapedInput.shape.length; i++) {
            dims.push(i);
        }

        const mean = reshapedInput.mean(dims, true);
        const centered = reshapedInput.sub(mean);
        const variance = centered.pow(2).mean(dims, true);
        let normalized = centered.div(variance.add(eps).sqrt());

        // Reshape back: [N, G, C//G, ...spatial] -> [N, C, ...spatial]
        normalized = normalized.reshape(this.shape);

        const numChannels = this.shape[1];

        if (weight) {
            // Reshape weight to [1, C, 1, 1, ...] for broadcasting
            weight = this.handleOther(weight);
            const weightShape = [1, numChannels, ...Array(spatialDims.length).fill(1)];
            const weightReshaped = weight.reshape(weightShape);
            normalized = normalized.mul(weightReshaped);
        }

        if (bias) {
            // Reshape bias to [1, C, 1, 1, ...] for broadcasting
            bias = this.handleOther(bias);
            const biasShape = [1, numChannels, ...Array(spatialDims.length).fill(1)];
            const biasReshaped = bias.reshape(biasShape);
            normalized = normalized.add(biasReshaped);
        }

        return normalized;
    }

    // Functional scaled dot product attention
    scaledDotProductAttention(
        key: Tensor | TensorValue,
        value: Tensor | TensorValue,
        attnMask?: Tensor,
        dropout = 0,
        isCausal = false,
        scale?: number
    ): Tensor {
        key = this.handleOther(key);
        value = this.handleOther(value);

        const targetLen = this.shape[this.shape.length - 2];
        const sourceLen = key.shape[key.shape.length - 2];
        const dimSize = this.shape[this.shape.length - 1];

        // Attention scores
        let scores = this.matmul(key.transpose(-2, -1)).div(scale ?? Math.sqrt(dimSize));

        // Set attention mask to causal mask if specified
        if (isCausal) {
            attnMask = Tensor.ones([targetLen, sourceLen], { device: this.device }).triu(1);
        }

        // Apply attention mask if specified
        if (attnMask) {
            scores = scores.maskedFill(attnMask, -Infinity);
        }

        // Calculate attention weights
        let attnWeights = scores.softmax().dropout(dropout);

        // Apply attention to values
        return attnWeights.matmul(value);
    }

    // Utility to create a new tensor filled with a number
    static full(shape: number[], num: number, options: TensorOptions = {}): Tensor {
        if (shape.length === 0) return new Tensor(num, options);

        const outputSize = Tensor.shapeToSize(shape);
        const outputValue = new TypedArray[options.dtype ?? "float32"](outputSize).fill(num);

        return new Tensor(outputValue, {
            shape,
            offset: 0,
            numel: outputSize,
            ...options
        });
    }

    // Utility to create a new tensor with shape of another tensor, filled with a number
    static fullLike(tensor: Tensor, num: number, options: TensorOptions = {}): Tensor {
        if (tensor.shape.length === 0) return new Tensor(num, {
            offset: 0,
            device: tensor.device,
            dtype: tensor.dtype,
            ...options
        });

        return new Tensor(new TypedArray[options.dtype ?? tensor.dtype](tensor.numel).fill(num), {
            shape: tensor.shape,
            offset: 0,
            numel: tensor.numel,
            device: tensor.device,
            dtype: tensor.dtype,
            ...options
        });
    }

    // Utility to create a new tensor filled with 1
    static ones(shape?: number[], options: TensorOptions = {}): Tensor {
        if (typeof shape === "undefined" || shape.length === 0) return new Tensor(1, options);

        const outputSize = Tensor.shapeToSize(shape);
        const outputValue = new TypedArray[options.dtype ?? "float32"](outputSize).fill(1);

        return new Tensor(outputValue, {
            shape,
            offset: 0,
            numel: outputSize,
            ...options
        });
    }

    // Utility to create a new tensor with shape of another tensor, filled with 1
    static onesLike(tensor: Tensor, options: TensorOptions = {}): Tensor {
        if (tensor.shape.length === 0) return new Tensor(1, {
            offset: 0,
            device: tensor.device,
            dtype: tensor.dtype,
            ...options
        });

        return new Tensor(new TypedArray[options.dtype ?? tensor.dtype](tensor.numel).fill(1), {
            shape: tensor.shape,
            offset: 0,
            numel: tensor.numel,
            device: tensor.device,
            dtype: tensor.dtype,
            ...options
        });
    }

    // Utility to create a new tensor filled with 0
    static zeros(shape?: number[], options: TensorOptions = {}): Tensor {
        if (typeof shape === "undefined" || shape.length === 0) return new Tensor(0, options);

        const outputSize = Tensor.shapeToSize(shape);
        const outputValue = new TypedArray[options.dtype ?? "float32"](outputSize).fill(0);

        return new Tensor(outputValue, {
            shape,
            offset: 0,
            numel: outputSize,
            ...options
        });
    }

    // Utility to create a new tensor with shape of another tensor, filled with 0
    static zerosLike(tensor: Tensor, options: TensorOptions = {}): Tensor {
        if (tensor.shape.length === 0) return new Tensor(0, {
            offset: 0,
            device: tensor.device,
            dtype: tensor.dtype,
            ...options
        });

        return new Tensor(new TypedArray[options.dtype ?? tensor.dtype](tensor.numel).fill(0), {
            shape: tensor.shape,
            offset: 0,
            numel: tensor.numel,
            device: tensor.device,
            dtype: tensor.dtype,
            ...options
        });
    }

    // Utility to create a new tensor filled with a random number with uniform distribution from 0 to 1
    static rand(shape?: number[], options: TensorOptions = {}): Tensor {
        if (typeof shape === "undefined" || shape.length === 0) return new Tensor(randUniform(), options);

        const outputSize = Tensor.shapeToSize(shape);
        const outputValue = new TypedArray[options.dtype ?? "float32"](outputSize);

        for (let index = 0; index < outputValue.length; index++) {
            outputValue[index] = randUniform();
        }

        return new Tensor(outputValue, {
            shape,
            offset: 0,
            numel: outputSize,
            ...options
        });
    }

    // Utility to create a new tensor with shape of another tensor, filled with a random number with uniform distribution from 0 to 1
    static randLike(tensor: Tensor, options: TensorOptions = {}): Tensor {
        if (tensor.shape.length === 0) return new Tensor(randUniform(), {
            offset: 0,
            device: tensor.device,
            dtype: tensor.dtype,
            ...options
        });

        const outputValue = new TypedArray[options.dtype ?? tensor.dtype](tensor.numel);

        for (let index = 0; index < outputValue.length; index++) {
            outputValue[index] = randUniform();
        }

        return new Tensor(outputValue, {
            shape: tensor.shape,
            offset: 0,
            numel: tensor.numel,
            device: tensor.device,
            dtype: tensor.dtype,
            ...options
        });
    }

    // Utility to create a new tensor filled with a random number with normal distribution of mean=0 and stddev=1
    static randn(shape?: number[], options: TensorOptions = {}): Tensor {
        if (typeof shape === "undefined" || shape.length === 0) return new Tensor(randNormal(), options);

        const outputSize = Tensor.shapeToSize(shape);
        const outputValue = new TypedArray[options.dtype ?? "float32"](outputSize);

        for (let index = 0; index < outputValue.length; index++) {
            outputValue[index] = randNormal();
        }

        return new Tensor(outputValue, {
            shape,
            offset: 0,
            numel: outputSize,
            ...options
        });
    }

    // Utility to create a new tensor with shape of another tensor, filled with a random number with normal distribution of mean=0 and stddev=1
    static randnLike(tensor: Tensor, options: TensorOptions = {}): Tensor {
        if (tensor.shape.length === 0) return new Tensor(randNormal(), {
            offset: 0,
            device: tensor.device,
            dtype: tensor.dtype,
            ...options
        });

        const outputValue = new TypedArray[options.dtype ?? tensor.dtype](tensor.numel);

        for (let index = 0; index < outputValue.length; index++) {
            outputValue[index] = randNormal();
        }

        return new Tensor(outputValue, {
            shape: tensor.shape,
            offset: 0,
            numel: tensor.numel,
            device: tensor.device,
            dtype: tensor.dtype,
            ...options
        });
    }

    // Utility to create a new tensor filled with a random integer between low and high
    static randint(shape: number[], low: number, high: number, options: TensorOptions = {}): Tensor {
        if (shape.length === 0) return new Tensor(randInt(low, high), options);

        const outputSize = Tensor.shapeToSize(shape);
        const outputValue = new TypedArray[options.dtype ?? "int32"](outputSize);

        for (let index = 0; index < outputValue.length; index++) {
            outputValue[index] = randInt(low, high);
        }

        return new Tensor(outputValue, {
            shape,
            offset: 0,
            numel: outputSize,
            dtype: "int32",
            ...options
        });
    }

    // Utility to create a new tensor with shape of another tensor, filled with a random integer between low and high
    static randintLike(tensor: Tensor, low: number, high: number, options: TensorOptions = {}): Tensor {
        if (tensor.shape.length === 0) return new Tensor(randInt(low, high), {
            offset: 0,
            device: tensor.device,
            dtype: tensor.dtype,
            ...options
        });

        const outputValue = new TypedArray[options.dtype ?? tensor.dtype](tensor.numel);

        for (let index = 0; index < outputValue.length; index++) {
            outputValue[index] = randInt(low, high);
        }

        return new Tensor(outputValue, {
            shape: tensor.shape,
            offset: 0,
            numel: tensor.numel,
            device: tensor.device,
            dtype: tensor.dtype,
            ...options
        });
    }

    // Utility to create a new tensor filled with integers from 0 to n, randomly shuffled
    static randperm(n: number, options: TensorOptions = {}): Tensor {
        const outputValue = new TypedArray[options.dtype ?? "int32"](n);

        for (let i = 0; i < n; i++) {
            outputValue[i] = i;
        }

        fyShuffle(outputValue);

        return new Tensor(outputValue, {
            shape: [n],
            offset: 0,
            numel: n,
            dtype: "int32",
            ...options
        });
    }

    // Utility to create a new tensor filled with a random number with normal distribution of custom mean and stddev
    static normal(shape: number[], mean: number, stdDev: number, options: TensorOptions = {}): Tensor {
        if (shape.length === 0) return new Tensor(randNormal(mean, stdDev), options);

        const outputSize = Tensor.shapeToSize(shape);
        const outputValue = new TypedArray[options.dtype ?? "float32"](outputSize);

        for (let index = 0; index < outputValue.length; index++) {
            outputValue[index] = randNormal(mean, stdDev);
        }

        return new Tensor(outputValue, {
            shape,
            offset: 0,
            numel: outputSize,
            ...options
        });
    }

    // Utility to create a new tensor filled with a random number with uniform distribution from low to high
    static uniform(shape: number[], low: number, high: number, options: TensorOptions = {}): Tensor {
        if (shape.length === 0) return new Tensor(randUniform(low, high), options);

        const outputSize = Tensor.shapeToSize(shape);
        const outputValue = new TypedArray[options.dtype ?? "float32"](outputSize);

        for (let index = 0; index < outputValue.length; index++) {
            outputValue[index] = randUniform(low, high);
        }

        return new Tensor(outputValue, {
            shape,
            offset: 0,
            numel: outputSize,
            ...options
        });
    }

    // Utility to create an 1D tensor from a range incrementing with "step"
    static arange(start: number, stop?: number, step = 1, options: TensorOptions = {}): Tensor {
        if (typeof stop === "undefined") {
            stop = start;
            start = 0;
        }

        const outputSize = Math.ceil((stop - start) / step);
        const outputShape = [outputSize];
        const outputValue = new TypedArray[options.dtype ?? "float32"](outputSize);

        for (let index = 0; index < outputValue.length; index++) {
            outputValue[index] = start + step * index;
        }

        return new Tensor(outputValue, {
            shape: outputShape,
            offset: 0,
            numel: outputSize,
            ...options
        });
    }

    // Utility to create an 1D tensor from a range evenly spaced out with a given amount of steps
    static linspace(start: number, stop: number, steps: number, options: TensorOptions = {}): Tensor {
        if (steps <= 0) throw new Error("Steps must be positive");
        if (steps === 1) {
            return new Tensor([start], { shape: [1], numel: 1, ...options });
        }

        const step = (stop - start) / (steps - 1);
        const outputValue = new TypedArray[options.dtype ?? "float32"](steps);

        for (let index = 0; index < steps; index++) {
            outputValue[index] = start + step * index;
        }
        // Ensure we hit the endpoint exactly (avoids floating point errors)
        outputValue[steps - 1] = stop;

        return new Tensor(outputValue, {
            shape: [steps],
            offset: 0,
            numel: steps,
            ...options
        });
    }

    // Utility to create a 2D tensor with its main diagonal filled with 1s and others with 0s
    static eye(n: number, m: number = n, options: TensorOptions = {}): Tensor {
        const outputSize = n * m;
        const outputShape = [n, m];
        const outputStrides = Tensor.getStrides(outputShape);
        const outputValue = new TypedArray[options.dtype ?? "float32"](outputSize).fill(0);

        for (let i = 0; i < Math.min(n, m); i++) {
            outputValue[i * outputStrides[0] + i * outputStrides[1]] = 1;
        }

        return new Tensor(outputValue, {
            shape: outputShape,
            offset: 0,
            strides: outputStrides,
            numel: outputSize,
            ...options
        });
    }

    // Reverse-mode autodiff call
    backward(options: { zeroGrad?: boolean } = {}) {
        // Init
        const zeroGrad = options.zeroGrad ?? true;

        // Build topological order
        const topo: Tensor[] = [];
        const visited: Set<Tensor> = new Set();

        // Iterative post-order DFS: recursion overflows the call stack on long graphs
        const stack: [Tensor, boolean][] = [[this, false]];

        while (stack.length > 0) {
            const [node, childrenDone] = stack.pop()!;

            if (childrenDone) {
                topo.push(node);
                continue;
            }

            // Only collects unvisited node and node that requires gradient
            if (visited.has(node) || !node.requiresGrad || Tensor.noGrad) continue;

            visited.add(node);

            // Reset grad to zeros if specified
            if (zeroGrad) {
                delete node.grad;
            }

            stack.push([node, true]);
            for (const child of node.children) stack.push([child, false]);
        }

        // Feed backward to calculate gradient
        this.grad = Tensor.onesLike(this);

        for (let index = topo.length - 1; index > -1; index--) {
            topo[index].gradFn();
        }
    }

    // Returns the raw number/nD array form of tensor
    val(): TensorValue {
        if (this.shape.length === 0) return this.value[0];

        function buildNested(
            data: MemoryBuffer,
            shape: number[],
            strides: number[],
            baseIndex = 0,
            dim = 0
        ): TensorValue {
            if (dim === shape.length - 1) {
                // Last dimension: extract elements using actual stride
                const result = [];

                for (let i = 0; i < shape[dim]; i++) {
                    result.push(data[baseIndex + i * strides[dim]]);
                }

                return result;
            }

            // Recursive case: build nested structure
            const result = [];

            for (let i = 0; i < shape[dim]; i++) {
                result.push(buildNested(data, shape, strides, baseIndex + i * strides[dim], dim + 1));
            }

            return result;
        }

        return buildNested(this.value, this.shape, this.strides, this.offset);
    }

    // Returns the nicely Pytorch-like formatted string form
    toString(): string {
        if (this.numel === 0) return this.shape.length === 1 ? "tensor([])" : `tensor([], shape=[${this.shape}])`;

        const val = this.val();

        // Format a single number
        const formatNum = (n: number): string => {
            // For ints with int dtype
            if (this.dtype.includes("int")) return n.toFixed(0);
            // For ints with float dtype
            if (Number.isInteger(n) && Math.abs(n) < 1e8) return n.toFixed(0) + ".";
            // For floats
            return n.toString();
        };

        // Handle scalar
        if (typeof val === "number") {
            return `tensor(${formatNum(val)})`;
        }

        // Collect all numbers to find max width for alignment
        const collectNumbers = (v: TensorValue): number[] => {
            if (typeof v === "number") return [v];
            return (v as TensorValue[]).flatMap(collectNumbers);
        };

        const allNumbers = collectNumbers(val);
        const maxWidth = Math.max(...allNumbers.map((n) => formatNum(n).length));

        const ndim = this.shape.length;
        const baseIndent = "tensor(".length; // 7

        const formatNested = (v: TensorValue, depth: number): string => {
            if (typeof v === "number") {
                return formatNum(v).padStart(maxWidth);
            }

            const arr = v as TensorValue[];

            // Innermost dimension: format as single line [x, y, z]
            if (arr.length > 0 && typeof arr[0] === "number") {
                const elements = arr.map((x) =>
                    formatNum(x as number).padStart(maxWidth)
                );
                return `[${elements.join(", ")}]`;
            }

            // Number of blank lines between elements at this depth
            // Deeper = fewer blank lines (0 between rows, 1 between 2D blocks, etc.)
            const blankLines = Math.max(0, ndim - depth - 2);
            const separator = ",\n" + "\n".repeat(blankLines);
            const innerIndent = " ".repeat(baseIndent + depth + 1);

            const formatted = arr.map((item, i) => {
                const str = formatNested(item, depth + 1);
                return i === 0 ? "[" + str : innerIndent + str;
            });

            return formatted.join(separator) + "]";
        };

        return "tensor(" + formatNested(val, 0) + ")";
    }

    // Returns a view of the tensor with gradient turned off and detaches from autograd
    detach(): Tensor {
        return new Tensor(this.value, {
            shape: this.shape,
            strides: this.strides,
            offset: this.offset,
            numel: this.numel,
            device: this.device,
            dtype: this.dtype,
            requiresGrad: false
        })
    }

    // Returns a copy of the tensor (with new data allocation) and keeps grad connection
    clone(): Tensor {
        let out;

        if (this.shape.length === 0) {
            out = new Tensor(this.value[0], {
                shape: [],
                strides: [],
                offset: 0,
                numel: 1,
                device: this.device,
                dtype: this.dtype
            });
        } else {
            const contiguous = this.isContiguous();
            const outputStrides = contiguous ? this.strides : Tensor.getStrides(this.shape);
            const outputSize = this.numel;
            const outputValue = new TypedArray[this.dtype](outputSize);

            if (contiguous) {
                for (let index = 0; index < outputSize; index++) {
                    outputValue[index] = this.value[this.offset + index];
                }
            } else {
                const indices = Tensor.stridedIndices(this.shape, this.strides, this.offset);

                for (let index = 0; index < outputSize; index++) {
                    outputValue[index] = this.value[indices[index]];
                }
            }

            out = new Tensor(outputValue, {
                shape: this.shape,
                strides: outputStrides,
                offset: 0,
                numel: outputSize,
                device: this.device,
                dtype: this.dtype
            });
        }

        if (this.requiresGrad) {
            out.requiresGrad = true;
            out.children.push(this);
            out.gradFn = () => {
                Tensor.addGrad(this, out.grad as Tensor);
            }
        }

        return out;
    }

    // Returns this tensor with value replaced with the value of another tensor
    replace(other: Tensor | TensorValue): Tensor {
        other = this.handleOther(other);

        // Verify shape
        if (this.shape.length !== other.shape.length) {
            throw new Error("Shape mismatch when trying to do tensor value replacement");
        }

        for (let index = 0; index < this.shape.length; index++) {
            if (this.shape[index] !== other.shape[index]) {
                throw new Error("Shape mismatch when trying to do tensor value replacement");
            }
        }

        // Reassign values
        this.value = other.value;
        this.strides = other.strides;
        this.offset = other.offset;
        this.device = other.device;
        this.dtype = other.dtype;

        return this;
    }

    // Op to return a new tensor casted to another dtype
    cast(dtype: dtype): Tensor {
        if (this.dtype === dtype) return this;

        const out = new Tensor(this.value, {
            shape: this.shape,
            strides: this.strides,
            offset: this.offset,
            numel: this.numel,
            device: this.device,
            dtype: dtype
        });

        // Like PyTorch, only casts to a float dtype are differentiable
        if (this.requiresGrad && dtype.startsWith("float")) {
            out.requiresGrad = true;
            out.children.push(this);
            out.gradFn = () => {
                // addGrad casts the gradient back to this tensor's dtype
                Tensor.addGrad(this, out.grad as Tensor);
            };
        }

        return out;
    }

    // Aliases for type casting
    float(): Tensor {
        return this.cast("float32");
    }

    double(): Tensor {
        return this.cast("float64");
    }

    half(): Tensor {
        return this.cast("float16");
    }

    int(): Tensor {
        return this.cast("int32");
    }

    short(): Tensor {
        return this.cast("int16");
    }

    // Holds all available backends
    static backends: Map<string, Backend> = new Map();

    // Op to transfer tensor to another device
    to(device: string): Tensor {
        if (device === "cpu") return this;

        const backend = Tensor.backends.get(device);

        if (backend && backend.transfer) {
            return backend.transfer(this);
        }

        throw new Error(`No device found to transfer tensor to or a handler is not implemented for device.`);
    }

    // Op to transfer tensor to another device in-place
    to_(device: string): Tensor {
        if (device === "cpu") return this;

        const backend = Tensor.backends.get(this.device);

        if (backend && backend.create) {
            backend.create(this);
            return this;
        }

        throw new Error(`No device found to transfer tensor to or a handler is not implemented for device.`);
    }
}
