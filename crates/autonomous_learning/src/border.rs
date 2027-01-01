// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
// © Code 2020–2027 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — the border between the learning engine and its C callers

//! What a call from C answers, and a panic that does not cross the border.

use std::panic::{catch_unwind, AssertUnwindSafe};

/// Return the version of the C interface.
///
/// Since version 2 a function without a value answers with one of the status codes below, and spike
/// arrays arrive as bytes. A library without this function speaks version 1, whose functions
/// answered nothing.
#[no_mangle]
pub extern "C" fn learning_abi_version() -> u32 {
    2
}

/// The call did its work. Releasing a null pointer counts as done too.
pub const STATUS_DONE: u32 = 0;

/// An argument was refused, and nothing changed.
pub const STATUS_REFUSED: u32 = 1;

/// This call panicked, or an earlier one that was changing the object, which may be half advanced.
///
/// After a change every further call answers so until the object is reset. It can always be destroyed.
pub const STATUS_PANICKED: u32 = 2;

/// The device returned no weights, and the buffer of the caller is unchanged.
pub const STATUS_UNAVAILABLE: u32 = 3;

/// Run the body of an exported function and answer `panicked` if it panics.
///
/// A panic that reaches the border of an `extern "C"` function ends the whole process, and with
/// it the interpreter that called. The message of the panic goes to standard error as usual.
pub(crate) fn contained<T>(panicked: T, body: impl FnOnce() -> T) -> T {
    catch_unwind(AssertUnwindSafe(body)).unwrap_or(panicked)
}

/// An object behind a pointer of the C interface, with the memory of a panic.
pub struct Held<T> {
    pub(crate) object: T,
    failed: bool,
}

impl<T> Held<T> {
    /// Move an object to the heap and hand its pointer to the foreign owner.
    pub(crate) fn into_raw(object: T) -> *mut Self {
        Box::into_raw(Box::new(Self {
            object,
            failed: false,
        }))
    }

    /// Return the object for reading, unless a call on it panicked before.
    pub(crate) fn read(&self) -> Option<&T> {
        (!self.failed).then_some(&self.object)
    }

    /// Return the object for a change, unless a call on it panicked before.
    pub(crate) fn change(&mut self) -> Option<Change<'_, T>> {
        (!self.failed).then(|| Change(self))
    }

    /// Return the object for a reset, which is also the way back after a panic.
    pub(crate) fn reset(&mut self) -> Change<'_, T> {
        Change(self)
    }
}

/// One change of a held object. It marks the object when the change ends in a panic.
pub(crate) struct Change<'a, T>(&'a mut Held<T>);

impl<T> std::ops::Deref for Change<'_, T> {
    type Target = T;

    fn deref(&self) -> &T {
        &self.0.object
    }
}

impl<T> std::ops::DerefMut for Change<'_, T> {
    fn deref_mut(&mut self) -> &mut T {
        &mut self.0.object
    }
}

impl<T> Drop for Change<'_, T> {
    fn drop(&mut self) {
        self.0.failed = std::thread::panicking();
    }
}

/// Tell whether every byte is the C representation of a `bool`.
///
/// The arrays come from a foreign caller as bytes: a Rust `bool` with any other value would be
/// undefined behaviour before the first line of this library could look at it.
pub(crate) fn are_flags(bytes: &[u8]) -> bool {
    bytes.iter().all(|byte| *byte <= 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_interface_names_its_version() {
        assert_eq!(learning_abi_version(), 2);
    }

    #[test]
    fn a_body_answers_for_itself_and_a_panic_gets_the_given_answer() {
        assert_eq!(contained(STATUS_PANICKED, || STATUS_DONE), STATUS_DONE);
        assert_eq!(
            contained(STATUS_PANICKED, || Vec::<u32>::new()[0]),
            STATUS_PANICKED
        );
    }

    #[test]
    fn an_object_refuses_every_call_after_a_panic_until_it_is_reset() {
        // SAFETY: the pointer comes from `into_raw` and is taken back once.
        let mut held = unsafe { Box::from_raw(Held::into_raw(vec![1_u32, 2])) };
        assert_eq!(held.read(), Some(&vec![1, 2]));
        let answer = contained(STATUS_PANICKED, || {
            let mut values = held.change().expect("no call has panicked yet");
            values[0] = 7;
            values[2]
        });
        assert_eq!(answer, STATUS_PANICKED);
        for _ in 0..2 {
            assert!(held.read().is_none());
            assert!(held.change().is_none());
        }
        held.reset().clear();
        assert_eq!(held.read(), Some(&vec![]));
        assert!(held.change().is_some());
    }

    #[test]
    fn a_reset_that_panics_leaves_the_object_refused() {
        // SAFETY: the pointer comes from `into_raw` and is taken back once.
        let mut held = unsafe { Box::from_raw(Held::into_raw(vec![1_u32])) };
        assert_eq!(contained(0, || held.reset()[1]), 0);
        assert!(held.read().is_none());
    }

    #[test]
    fn only_zero_and_one_are_flags() {
        assert!(are_flags(&[]));
        assert!(are_flags(&[0, 1, 1, 0]));
        assert!(!are_flags(&[0, 1, 2]));
        assert!(!are_flags(&[255]));
    }
}
