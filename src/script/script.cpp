#include "script/script.hpp"

#include <quickjs.h>

#include <array>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

namespace engine::script {
namespace {

using Clock = std::chrono::steady_clock;

class Value {
public:
    Value(JSContext* context, JSValue value) : context_(context), value_(value) {}
    ~Value() { JS_FreeValue(context_, value_); }
    Value(const Value&) = delete;
    Value& operator=(const Value&) = delete;
    JSValue get() const { return value_; }
    JSValue release() { return std::exchange(value_, JS_UNDEFINED); }

private:
    JSContext* context_;
    JSValue value_;
};

std::string error(JSContext* context) {
    const Value value(context, JS_GetException(context));
    const char* message = JS_ToCString(context, value.get());
    const std::string result = message ? message : "JavaScript execution failed";
    if (message) {
        JS_FreeCString(context, message);
    }
    return result;
}

JSValue toScriptValue(JSContext* context, const nlohmann::json& json) {
    using Type = nlohmann::json::value_t;
    switch (json.type()) {
    case Type::null:
        return JS_NULL;
    case Type::boolean:
        return JS_NewBool(context, json.get<bool>());
    case Type::number_integer:
        return JS_NewInt64(context, json.get<int64_t>());
    case Type::number_unsigned:
        return JS_NewFloat64(context, static_cast<double>(json.get<uint64_t>()));
    case Type::number_float: {
        const auto number = json.get<double>();
        return std::isfinite(number) ? JS_NewFloat64(context, number) : JS_NULL;
    }
    case Type::string: {
        const auto& string = json.get_ref<const std::string&>();
        return JS_NewStringLen(context, string.data(), string.size());
    }
    case Type::array: {
        Value array(context, JS_NewArray(context));
        if (JS_IsException(array.get())) { return JS_EXCEPTION; }
        uint32_t index = 0;
        for (const auto& item : json) {
            const auto value = toScriptValue(context, item);
            if (JS_IsException(value) || JS_DefinePropertyValueUint32(context, array.get(), index++, value, JS_PROP_C_W_E) < 0) {
                return JS_EXCEPTION;
            }
        }
        return array.release();
    }
    case Type::object: {
        Value object(context, JS_NewObject(context));
        if (JS_IsException(object.get())) { return JS_EXCEPTION; }
        for (const auto& [key, item] : json.items()) {
            Value value(context, toScriptValue(context, item));
            if (JS_IsException(value.get())) { return JS_EXCEPTION; }
            const auto atom = JS_NewAtomLen(context, key.data(), key.size());
            if (atom == JS_ATOM_NULL) { return JS_EXCEPTION; }
            const int defined = JS_DefinePropertyValue(context, object.get(), atom, value.release(), JS_PROP_C_W_E);
            JS_FreeAtom(context, atom);
            if (defined < 0) { return JS_EXCEPTION; }
        }
        return object.release();
    }
    default: {
        const auto data = json.dump();
        return JS_ParseJSON(context, data.data(), data.size(), "<ui-event>");
    }
    }
}

} // namespace

struct Script::State {
    JSRuntime* runtime = nullptr;
    JSContext* context = nullptr;
    Clock::time_point deadline{};

    ~State() {
        if (context) { JS_FreeContext(context); }
        if (runtime) { JS_FreeRuntime(runtime); }
    }

    static int interrupt(JSRuntime*, void* opaque) {
        return Clock::now() >= static_cast<State*>(opaque)->deadline;
    }
};

Script::Script(std::string_view source, std::string_view name)
    : Script(std::array{Source{std::string(source), std::string(name)}}) {}

Script::Script(std::span<const Source> sources)
    : state_(std::make_unique<State>()) {
    state_->runtime = JS_NewRuntime();
    if (!state_->runtime) {
        throw std::runtime_error("Could not create JavaScript runtime");
    }
    JS_SetMemoryLimit(state_->runtime, 16 * 1024 * 1024);
    JS_SetMaxStackSize(state_->runtime, 512 * 1024);
    JS_SetInterruptHandler(state_->runtime, State::interrupt, state_.get());
    state_->context = JS_NewContext(state_->runtime);
    if (!state_->context) {
        throw std::runtime_error("Could not create JavaScript context");
    }
    state_->deadline = Clock::now() + std::chrono::milliseconds(50);
    for (const auto& source : sources) {
        const Value evaluated(state_->context, JS_Eval(state_->context, source.code.c_str(), source.code.size(),
            source.name.c_str(), JS_EVAL_TYPE_GLOBAL | JS_EVAL_FLAG_STRICT));
        if (JS_IsException(evaluated.get())) {
            throw std::runtime_error(source.name + ": " + error(state_->context));
        }
    }
    const Value global(state_->context, JS_GetGlobalObject(state_->context));
    const Value function(state_->context, JS_GetPropertyStr(state_->context, global.get(), "onUiEvent"));
    if (!JS_IsFunction(state_->context, function.get())) {
        throw std::runtime_error("UI script must define onUiEvent");
    }
}

Script::~Script() = default;

nlohmann::json Script::update(const nlohmann::json& snapshot) {
    const auto context = state_->context;
    // A script that hangs is stopped. The clock on the wall also counts time in which other programs had the processor,
    // so the limit is far above what a frame should take.
    state_->deadline = Clock::now() + std::chrono::milliseconds(80);
    const Value argument(context, toScriptValue(context, snapshot));
    const Value global(context, JS_GetGlobalObject(context));
    const Value entry(context, JS_GetPropertyStr(context, global.get(), "onUiEvent"));
    JSValue parameters[] = {argument.get()};
    if (JS_IsException(argument.get()) || !JS_IsFunction(context, entry.get())) {
        throw std::runtime_error("UI script could not receive an event");
    }
    const Value result(context, JS_Call(context, entry.get(), global.get(), 1, parameters));
    if (JS_IsException(result.get())) {
        throw std::runtime_error(error(context));
    }
    if (JS_IsUndefined(result.get()) || JS_IsNull(result.get())) {
        return nullptr;
    }
    const Value serialized(context, JS_JSONStringify(context, result.get(), JS_UNDEFINED, JS_UNDEFINED));
    if (JS_IsException(serialized.get())) {
        throw std::runtime_error(error(context));
    }
    size_t length = 0;
    const char* bytes = JS_ToCStringLen(context, &length, serialized.get());
    if (!bytes) {
        throw std::runtime_error("UI script result must be JSON");
    }
    try {
        auto parsed = nlohmann::json::parse(bytes, bytes + length);
        JS_FreeCString(context, bytes);
        return parsed;
    } catch (...) {
        JS_FreeCString(context, bytes);
        throw;
    }
}

} // namespace engine::script
